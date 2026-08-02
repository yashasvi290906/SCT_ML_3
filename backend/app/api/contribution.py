import logging
from typing import Annotated

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status

from app.core.config import settings
from app.core.dependencies import upload_rate_limit
from app.core.logging import log_contribution
from app.core.security import (
    MAX_FILES_PER_REQUEST,
    sanitize_string,
    secure_filename,
    validate_image_bytes,
    validate_upload_size,
)
from app.database import PendingContributionRepository, get_database
from app.schemas.contribution import (
    ContributionResponse,
    DuplicateCandidate,
)
from app.services.analytics import analytics
from app.services.cloudinary import cloudinary_service
from app.services.duplicate_check import DuplicateCheckService

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Contribution"])

_duplicate_checker: DuplicateCheckService | None = None


def _get_duplicate_checker() -> DuplicateCheckService:
    global _duplicate_checker
    if _duplicate_checker is None:
        _duplicate_checker = DuplicateCheckService()
    return _duplicate_checker


@router.post(
    "/contribute",
    response_model=ContributionResponse,
    summary="Submit a contribution (images + breed info)",
    responses={
        200: {"description": "Contribution submitted successfully"},
        400: {"description": "Validation error"},
        409: {"description": "Possible duplicate detected — resubmit with force=true to override"},
        413: {"description": "File too large"},
    },
)
async def contribute(
    request: Request,
    contribution_type: Annotated[str, Form(description="existing_breed or new_breed")],
    breed_name: Annotated[str, Form(max_length=100, description="Existing or proposed breed name")],
    species: Annotated[str, Form(description="cat or dog")],
    origin: Annotated[str | None, Form(max_length=200)] = None,
    description: Annotated[str | None, Form(max_length=2000)] = None,
    notes: Annotated[str | None, Form(max_length=1000)] = None,
    force: Annotated[bool, Form(description="Set to true to bypass duplicate warning")] = False,
    images: Annotated[list[UploadFile], File(description="Up to 5 images (JPG/PNG, max 10 MB each)")] = [],
) -> ContributionResponse:
    upload_rate_limit(request)
    # ── sanitize text inputs ─────────────────────────────────────────
    contribution_type = sanitize_string(contribution_type)
    breed_name = sanitize_string(breed_name, 100)
    species = sanitize_string(species)
    origin = sanitize_string(origin, 200)
    description = sanitize_string(description, 2000)
    notes = sanitize_string(notes, 1000)

    # ── validate contribution_type ────────────────────────────────────
    if contribution_type not in ("existing_breed", "new_breed"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="contribution_type must be 'existing_breed' or 'new_breed'",
        )

    # ── validate breed_name not empty ─────────────────────────────────
    if not breed_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="breed_name is required",
        )

    # ── validate species ──────────────────────────────────────────────
    if species not in ("cat", "dog"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="species must be 'cat' or 'dog'",
        )

    # ── validate new-breed fields ─────────────────────────────────────
    if contribution_type == "new_breed":
        if not origin:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="origin is required when suggesting a new breed",
            )
        if not description:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="description is required when suggesting a new breed",
            )

    # ── validate images ──────────────────────────────────────────────
    if not images:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one image is required",
        )

    if len(images) > MAX_FILES_PER_REQUEST:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Maximum {MAX_FILES_PER_REQUEST} images allowed",
        )

    # ── read and validate image contents ──────────────────────────────
    image_urls: list[str] = []
    for img in images:
        contents = await img.read()

        ok, err = validate_upload_size(contents)
        if not ok:
            raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail=err)

        ok, err = validate_image_bytes(contents, img.filename)
        if not ok:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=err)

        arr = np.frombuffer(contents, dtype=np.uint8)
        decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if decoded is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Failed to decode '{img.filename}'. File may be corrupt.",
            )

        safe_name = secure_filename(img.filename, prefix="contrib")
        public_id = safe_name.rsplit(".", 1)[0]

        # Upload to Cloudinary if configured, otherwise use local path
        cloud_url = await cloudinary_service.upload(contents, public_id=public_id)
        image_urls.append(cloud_url if cloud_url else f"contributions/{safe_name}")

    # ── duplicate check (new breeds only) ─────────────────────────────
    duplicates: list[DuplicateCandidate] = []
    if contribution_type == "new_breed" and not force:
        checker = _get_duplicate_checker()
        raw = checker.check(breed_name, species, threshold=settings.DUPLICATE_THRESHOLD)
        duplicates = [DuplicateCandidate(**c) for c in raw]

        if duplicates:
            analytics.record_contribution(
                contribution_type=contribution_type,
                breed_name=breed_name,
                species=species,
                image_count=len(images),
                result="duplicate_flagged",
            )
            top = duplicates[0]
            msg = (
                f"Possible duplicate detected: '{breed_name}' is {top.total_score:.0%} similar "
                f"to '{top.breed_name}'. "
                "Review the candidates below. "
                "Resubmit with force=true to submit anyway."
            )
            return ContributionResponse(
                success=False,
                message=msg,
                contribution_id=None,
                possible_duplicates=duplicates,
            )

    # ── store in MongoDB ─────────────────────────────────────────────
    try:
        db = await get_database()
        repo = PendingContributionRepository(db)
    except RuntimeError:
        return ContributionResponse(
            success=False,
            message="Database is not configured. Contribution cannot be stored.",
            contribution_id=None,
        )

    contribution_id = await repo.submit(
        image_url=",".join(image_urls),
        suggested_breed=breed_name,
        species=species,
        confidence=0.0,
        top_predictions=[
            {"contribution_type": contribution_type},
            {"origin": origin or ""},
            {"description": description or ""},
            {"notes": notes or ""},
            {"force": force},
        ],
        contributor_ip="",
    )

    analytics.record_contribution(
        contribution_type=contribution_type,
        breed_name=breed_name,
        species=species,
        image_count=len(images),
        result="submitted",
    )

    log_contribution(
        contribution_id, contribution_type, breed_name, len(images),
        force=force, species=species,
    )

    return ContributionResponse(
        success=True,
        message=f"Your {type_label} has been received and is pending review. Thank you! (ID: {contribution_id})",
        contribution_id=contribution_id,
        possible_duplicates=duplicates,
    )
