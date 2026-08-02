"""PredictionApiService — v1 production prediction facade.

Thin orchestration layer over the inference engine
(:mod:`app.services.inference`).  Every prediction path in the versioned
API flows through here:

* ``predict_bytes``  — raw upload (multipart / base64)
* ``predict_url``    — remote image fetch with timeout + size caps
* ``predict_batch``  — multiple in-memory files (chunked forwards)
* ``predict_batch_zip`` — safe ZIP extraction + batch inference

Input validation (magic bytes, extension, size) reuses
:mod:`app.core.security`; no inference logic lives here.
"""

from __future__ import annotations

import base64
import io
import ipaddress
import logging
import socket
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

from PIL import Image

from app.core.config import settings
from app.core.exceptions import (
    AppError,
    BadRequestError,
    BatchTooLargeError,
    FileTooLargeError,
    ImageValidationError,
    ModelNotReadyError,
    UrlFetchError,
)
from app.core.logging import get_logger, log_prediction
from app.core.metrics import (
    record_inference_duration,
    record_prediction as record_prediction_metric,
)
from app.core.security import validate_image_bytes, validate_upload_size
from app.schemas.v1.batch import BatchFile, BatchItem, BatchV1Response
from app.services.analytics import analytics
from app.services.api import resolve_checkpoint_path
from app.services.inference import (
    InferenceConfig,
    InferencePredictor,
    InvalidImage,
    ModelNotLoaded,
    PredictionError,
)
from app.services.inference.batch import BatchPredictor
from app.services.inference.schemas import PredictionResult

logger = get_logger("prediction")

_MAX_URL_BYTES = settings.URL_FETCH_MAX_MB * 1024 * 1024

# SSRF guard: never fetch URLs that resolve to non-public address space
# (RFC 1918, loopback, link-local, cloud metadata, CGNAT, docs ranges).
_PRIVATE_NETWORKS: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = tuple(
    ipaddress.ip_network(net)
    for net in (
        "10.0.0.0/8",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "127.0.0.0/8",
        "169.254.0.0/16",
        "0.0.0.0/8",
        "100.64.0.0/10",
        "198.18.0.0/15",
        "192.0.0.0/24",
        "240.0.0.0/4",
        "::1/128",
        "::/128",
        "fc00::/7",
        "fe80::/10",
        "ff00::/8",
    )
)


def _is_private_ip(addr: ipaddress.IPAddress) -> bool:
    return (
        addr.is_loopback
        or addr.is_link_local
        or addr.is_private
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
        or any(addr in net for net in _PRIVATE_NETWORKS)
    )


def _validate_url_host(url: str) -> None:
    """Reject URLs whose hostname resolves to private/loopback/metadata IPs."""
    if settings.URL_FETCH_ALLOW_PRIVATE:
        return
    try:
        hostname = urlparse(url).hostname
    except ValueError:
        hostname = None
    if not hostname:
        raise UrlFetchError(message="URL must include a valid host")
    try:
        infos = socket.getaddrinfo(hostname, None)
    except socket.gaierror:
        raise UrlFetchError(message=f"Could not resolve host: {hostname}")
    for info in infos:
        try:
            addr = ipaddress.ip_address(info[4][0])
        except ValueError:
            continue
        if _is_private_ip(addr):
            raise UrlFetchError(
                message="URL resolves to a non-public address and cannot be fetched"
            )


# ZIP bomb protection: refuse members whose declared compression ratio or
# size exceeds safe bounds, and cap decompressed reads regardless of headers.
MAX_ZIP_RATIO = 200  # declared uncompressed / compressed
_READ_CHUNK = 64 * 1024


def _read_limited(reader, max_bytes: int) -> bytes:
    """Read *reader* into memory, raising FileTooLargeError past *max_bytes*.

    Guards against forged ZIP headers: decompressed data is capped even when
    the declared ``file_size`` lies.
    """
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = reader.read(_READ_CHUNK)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise FileTooLargeError(
                message=(
                    f"ZIP member exceeds the maximum size of "
                    f"{settings.MAX_UPLOAD_SIZE_MB} MB when decompressed"
                )
            )
        chunks.append(chunk)
    return b"".join(chunks)


@dataclass
class BatchOutcome:
    items: list[BatchItem] = field(default_factory=list)
    total: int = 0
    succeeded: int = 0
    failed: int = 0
    mean_latency_ms: float = 0.0
    model: str = ""
    model_version: str = ""
    batch_id: str = ""
    sources: dict[str, bytes] = field(default_factory=dict)

    def to_schema(self) -> BatchV1Response:
        return BatchV1Response(
            success=True,
            batch_id=self.batch_id,
            total=self.total,
            succeeded=self.succeeded,
            failed=self.failed,
            results=self.items,
            mean_latency_ms=round(self.mean_latency_ms, 2),
            model=self.model,
            model_version=self.model_version,
            timestamp=datetime.now(timezone.utc),
        )


class PredictionApiService:
    """Versioned prediction service over the shared inference engine.

    When constructed with an existing :class:`InferencePredictor` (as
    done by ``app.startup``), the model weights are shared with the
    legacy service — exactly one copy in memory per process.
    """

    def __init__(self, predictor: InferencePredictor | None = None) -> None:
        self._owns_predictor = predictor is None
        if predictor is None:
            config = InferenceConfig(checkpoint_path=resolve_checkpoint_path())
            predictor = InferencePredictor(config=config)
        self.predictor = predictor
        self.batch_predictor = BatchPredictor(self.predictor, max_workers=4, chunk_size=8)

    # ── Status ──────────────────────────────────────────────────────

    @property
    def loaded(self) -> bool:
        return bool(self.predictor.loader.loaded)

    @property
    def model_name(self) -> str:
        return self.predictor.model_name

    @property
    def model_version(self) -> str:
        return self.predictor.version

    @property
    def backend(self) -> str:
        return self.predictor.backend

    @property
    def device(self) -> str:
        return self.predictor.device

    @property
    def class_names(self) -> list[str]:
        return list(self.predictor.class_names)

    def ensure_loaded(self) -> None:
        """Force model load; raises ModelNotReadyError on failure."""
        try:
            self.predictor.ensure_loaded()
        except Exception as exc:  # noqa: BLE001
            logger.error("Model failed to load: %s", exc, exc_info=True)
            raise ModelNotReadyError(detail=str(exc)) from exc

    # ── Entry points ────────────────────────────────────────────────

    def predict_bytes(
        self,
        data: bytes,
        filename: str | None = None,
        top_k: int = settings.DEFAULT_TOP_K,
        source: str = "api",
        request_id: str = "",
    ) -> PredictionResult:
        """Validate and predict from raw image bytes."""
        self._validate_upload(data, filename)
        self.ensure_loaded()
        try:
            result = self.predictor.predict_from_bytes(
                data,
                top_k=top_k,
                request_id=request_id or None,
            )
        except InvalidImage as exc:
            raise ImageValidationError(detail=str(exc)) from exc
        except ModelNotLoaded as exc:
            raise ModelNotReadyError(detail=str(exc)) from exc
        except PredictionError as exc:
            logger.error("Prediction failed: %s", exc, exc_info=True)
            raise AppError(message="Prediction failed") from exc
        self._record(result, source)
        return result

    def predict_base64(
        self,
        encoded: str,
        filename: str | None = None,
        top_k: int = settings.DEFAULT_TOP_K,
        source: str = "base64",
        request_id: str = "",
    ) -> PredictionResult:
        """Validate and predict from a base64-encoded image string."""
        if not encoded or not isinstance(encoded, str):
            raise ImageValidationError(message="Invalid base64 image payload")
        payload = encoded.strip()
        if payload.startswith("data:"):
            payload = payload.split(",", 1)[-1] if "," in payload else payload
        try:
            data = base64.b64decode(payload, validate=True)
        except (ValueError, TypeError) as exc:
            raise ImageValidationError(message="Invalid base64 image payload", detail=str(exc)) from exc
        return self.predict_bytes(data, filename=filename, top_k=top_k, source=source, request_id=request_id)

    def predict_url(
        self,
        url: str,
        top_k: int = settings.DEFAULT_TOP_K,
        source: str = "url",
        request_id: str = "",
    ) -> PredictionResult:
        """Fetch a remote image (with timeout + size caps) and predict."""
        import httpx

        url = url.strip()
        if not url.lower().startswith(("http://", "https://")):
            raise UrlFetchError(message="URL must use http:// or https://")
        _validate_url_host(url)
        try:
            with httpx.Client(
                timeout=settings.URL_FETCH_TIMEOUT_SECONDS,
                follow_redirects=True,
                headers={"User-Agent": f"{settings.APP_NAME}/{settings.APP_VERSION}"},
                event_hooks={"redirect": [lambda request: _validate_url_host(str(request.url))]},
            ) as client:
                with client.stream("GET", url) as response:
                    if response.status_code >= 400:
                        raise UrlFetchError(message=f"Remote server returned HTTP {response.status_code}")
                    chunks: list[bytes] = []
                    total = 0
                    for chunk in response.iter_bytes():
                        total += len(chunk)
                        if total > _MAX_URL_BYTES:
                            raise FileTooLargeError(
                                message=f"Remote image too large. Maximum allowed: {settings.URL_FETCH_MAX_MB} MB"
                            )
                        chunks.append(chunk)
        except (httpx.TimeoutException, httpx.NetworkError, httpx.HTTPError) as exc:
            logger.warning("URL fetch failed: %s", exc)
            raise UrlFetchError(detail=str(exc)) from exc
        return self.predict_bytes(
            b"".join(chunks),
            filename=Path(url).name or None,
            top_k=top_k,
            source=source,
            request_id=request_id,
        )

    def predict_batch(
        self,
        files: list[BatchFile],
        top_k: int = settings.DEFAULT_TOP_K,
        request_id: str = "",
    ) -> BatchOutcome:
        """Predict many in-memory images with chunked batched forwards."""
        if not files:
            raise BadRequestError(message="No files provided")
        if len(files) > settings.MAX_BATCH_FILES:
            raise BatchTooLargeError(
                message=f"Batch exceeds the maximum of {settings.MAX_BATCH_FILES} files"
            )
        total_bytes = sum(len(f.contents) for f in files)
        if total_bytes > settings.MAX_BATCH_SIZE_MB * 1024 * 1024:
            raise BatchTooLargeError(
                message=f"Batch exceeds the maximum total size of {settings.MAX_BATCH_SIZE_MB} MB"
            )
        self.ensure_loaded()

        decoded: list[tuple[int, Image.Image]] = []
        items: list[BatchItem] = []
        sources: dict[str, bytes] = {}
        for index, file in enumerate(files):
            filename = file.filename or f"file_{index}"
            ok, err = self._validate_single(file.contents, filename)
            if not ok:
                items.append(BatchItem(filename=filename, error=err))
                continue
            image = _decode_pil(file.contents)
            if image is None:
                items.append(
                    BatchItem(filename=filename, error="Failed to decode image. File may be corrupt.")
                )
                continue
            decoded.append((index, image))
            items.append(BatchItem(filename=filename))
            sources[filename] = file.contents

        if decoded:
            images = [image for _, image in decoded]
            try:
                batch_result = self.batch_predictor.predict_images(
                    images,
                    top_k=top_k,
                    progress=False,
                )
                results = batch_result.results
            except ModelNotLoaded as exc:
                raise ModelNotReadyError(detail=str(exc)) from exc
            except Exception as exc:  # noqa: BLE001
                logger.error("Batch prediction failed: %s", exc, exc_info=True)
                raise AppError(message="Batch prediction failed") from exc
            for (index, _), result in zip(decoded, results):
                confidence_pct = round(result.confidence * 100, 2)
                recognized = result.confidence >= settings.CONFIDENCE_THRESHOLD
                items[index].prediction = result.prediction
                items[index].confidence = confidence_pct
                items[index].latency_ms = round(result.latency_ms, 2)
                items[index].recognized = recognized
                record_prediction_metric(result.prediction, recognized, "batch")
                log_prediction(result.prediction, result.confidence, recognized, result.latency_ms, source="batch")

        succeeded = sum(1 for it in items if it.error is None and it.prediction is not None)
        latencies = [it.latency_ms for it in items if it.latency_ms is not None]
        return BatchOutcome(
            items=items,
            total=len(files),
            succeeded=succeeded,
            failed=len(files) - succeeded,
            mean_latency_ms=sum(latencies) / len(latencies) if latencies else 0.0,
            model=self.model_name if self.loaded else "N/A",
            model_version=self.model_version,
            batch_id=request_id,
            sources=sources,
        )

    def predict_batch_zip(
        self,
        zip_bytes: bytes,
        filename: str = "batch.zip",
        top_k: int = settings.DEFAULT_TOP_K,
        request_id: str = "",
    ) -> BatchOutcome:
        """Extract a ZIP safely and predict every contained image."""
        if not zip_bytes[:4] == b"PK\x03\x04":
            raise ImageValidationError(message="Uploaded file is not a valid ZIP archive")
        if len(zip_bytes) > settings.MAX_BATCH_SIZE_MB * 1024 * 1024:
            raise BatchTooLargeError(
                message=f"Batch exceeds the maximum total size of {settings.MAX_BATCH_SIZE_MB} MB"
            )
        try:
            archive = zipfile.ZipFile(io.BytesIO(zip_bytes))
        except (zipfile.BadZipFile, OSError) as exc:
            raise ImageValidationError(message="Uploaded file is not a valid ZIP archive", detail=str(exc)) from exc

        with archive:
            infos = [info for info in archive.infolist() if not info.is_dir()]
            if not infos:
                raise BadRequestError(message="ZIP archive contains no files")
            if len(infos) > settings.MAX_BATCH_FILES:
                raise BatchTooLargeError(
                    message=f"Batch exceeds the maximum of {settings.MAX_BATCH_FILES} files"
                )
            total = sum(info.file_size for info in infos)
            if total > settings.MAX_BATCH_SIZE_MB * 1024 * 1024:
                raise BatchTooLargeError(
                    message=f"Batch exceeds the maximum total size of {settings.MAX_BATCH_SIZE_MB} MB"
                )
            max_member_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
            files: list[BatchFile] = []
            for info in infos:
                if not _safe_member_name(info.filename):
                    files.append(
                        BatchFile(
                            filename=info.filename,
                            contents=b"",
                        )
                    )
                    continue
                if info.file_size > max_member_bytes:
                    logger.warning("ZIP member too large: %s (%d bytes)", info.filename, info.file_size)
                    files.append(BatchFile(filename=info.filename, contents=b""))
                    continue
                if info.compress_size > 0 and info.file_size > MAX_ZIP_RATIO * info.compress_size:
                    logger.warning(
                        "ZIP member compression ratio too high (possible zip bomb): %s "
                        "(ratio=%.0f)",
                        info.filename, info.file_size / info.compress_size,
                    )
                    files.append(BatchFile(filename=info.filename, contents=b""))
                    continue
                try:
                    with archive.open(info) as member:
                        member_bytes = _read_limited(member, max_member_bytes)
                except FileTooLargeError:
                    logger.warning(
                        "ZIP member decompressed beyond limit: %s", info.filename
                    )
                    files.append(BatchFile(filename=info.filename, contents=b""))
                    continue
                except (zipfile.BadZipFile, RuntimeError, OSError) as exc:
                    logger.warning("ZIP member read failed: %s (%s)", info.filename, exc)
                    files.append(BatchFile(filename=info.filename, contents=b""))
                    continue
                files.append(BatchFile(filename=info.filename, contents=member_bytes))
        return self.predict_batch(files, top_k=top_k, request_id=request_id)

    # ── Helpers ─────────────────────────────────────────────────────

    def _validate_upload(self, data: bytes, filename: str | None) -> None:
        ok, err = validate_upload_size(data)
        if not ok:
            raise FileTooLargeError(detail=err)
        ok, err = validate_image_bytes(data, filename)
        if not ok:
            raise ImageValidationError(detail=err)

    def _validate_single(self, data: bytes, filename: str) -> tuple[bool, str]:
        ok, err = validate_upload_size(data)
        if not ok:
            return False, err
        ok, err = validate_image_bytes(data, filename)
        if not ok:
            return False, err
        return True, ""

    def _record(self, result: PredictionResult, source: str) -> None:
        recognized = result.confidence >= settings.CONFIDENCE_THRESHOLD
        record_prediction_metric(result.prediction, recognized, source)
        record_inference_duration(result.latency_ms / 1000.0)
        log_prediction(result.prediction, result.confidence, recognized, result.latency_ms, source=source)
        try:
            analytics.record_prediction(
                breed=result.prediction,
                confidence=result.confidence,
                recognized=recognized,
                inference_time_ms=result.latency_ms,
                top_breeds=[t.breed for t in result.top3],
            )
        except Exception:  # noqa: BLE001 - analytics must never break prediction
            logger.debug("Analytics record failed", exc_info=True)

    def close(self) -> None:
        if self._owns_predictor:
            try:
                self.predictor.loader.close()
            except Exception:  # noqa: BLE001
                logger.debug("Model close failed", exc_info=True)


def _decode_pil(data: bytes) -> Image.Image | None:
    """Decode bytes into an RGB PIL image (None when corrupt)."""
    try:
        return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:  # noqa: BLE001
        return None


def _safe_member_name(name: str) -> bool:
    """Reject zip-slip / absolute paths and path traversal members."""
    normalized = name.replace("\\", "/")
    if normalized.startswith("/") or ".." in PurePosixPath(normalized).parts:
        return False
    if PurePosixPath(normalized).is_absolute():
        return False
    return True
