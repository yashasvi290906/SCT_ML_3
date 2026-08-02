import logging
from typing import Annotated

from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.core.auth import admin_required
from app.core.dependencies import admin_rate_limit
from app.core.logging import get_logger
from app.database import (
    ApprovedContributionRepository,
    ModelVersionRepository,
    PendingContributionRepository,
    get_database,
)
from app.schemas.admin import (
    AdminActionRequest,
    AdminActionResponse,
    AdminContributionDetail,
    AdminContributionSummary,
    AdminListResponse,
)
from app.schemas.retraining import (
    DeployRequest,
    DeployResponse,
    ModelVersionListResponse,
    ModelVersionSummary,
    RetrainingRequest,
    RetrainingResponse,
    RetrainingReport,
)
from app.services.dataset_version import DatasetVersionService
from app.services.retraining import RetrainingService
from ml.training.config import training_config as default_training_config

logger = get_logger("app")

router = APIRouter(tags=["Admin"])


async def _get_db(db=Depends(get_database)):
    return db


async def _get_repos(db=Depends(get_database)) -> tuple[PendingContributionRepository, ApprovedContributionRepository]:
    return PendingContributionRepository(db), ApprovedContributionRepository(db)


def _summarise(doc: dict) -> AdminContributionSummary:
    top = doc.get("top_predictions", [])
    ctype = next(
        (t.get("contribution_type", "") for t in top if "contribution_type" in t),
        "",
    )
    images = doc.get("image_url", "")
    return AdminContributionSummary(
        _id=str(doc["_id"]),
        contribution_type=ctype or "existing_breed",
        breed_name=doc.get("suggested_breed", ""),
        species=doc.get("species", ""),
        status=doc.get("status", "pending"),
        image_count=len(images.split(",")) if images else 0,
        created_at=doc.get("created_at", ""),
    )


def _detail(doc: dict) -> AdminContributionDetail:
    top = doc.get("top_predictions", [])
    extract = {k: next((t.get(k, "") for t in top if k in t), "") for k in ("contribution_type", "origin", "description", "notes", "force")}
    return AdminContributionDetail(
        _id=str(doc["_id"]),
        contribution_type=extract.get("contribution_type", "existing_breed"),
        breed_name=doc.get("suggested_breed", ""),
        species=doc.get("species", ""),
        origin=extract.get("origin", ""),
        description=extract.get("description", ""),
        notes=extract.get("notes", ""),
        image_urls=doc.get("image_url", "").split(",") if doc.get("image_url") else [],
        status=doc.get("status", "pending"),
        force=extract.get("force", "false").lower() == "true" if isinstance(extract.get("force"), str) else bool(extract.get("force", False)),
        contributor_ip=doc.get("contributor_ip", ""),
        reviewed_by=doc.get("reviewed_by"),
        reviewed_at=doc.get("reviewed_at"),
        created_at=doc.get("created_at", ""),
    )


@router.get(
    "/admin/contributions",
    response_model=AdminListResponse,
    summary="List contributions by status",
)
async def list_contributions(
    status_filter: Annotated[str, Query(alias="status", description="Filter by status (pending / approved / rejected / needs_info)")] = "pending",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
    repos: tuple[PendingContributionRepository, ApprovedContributionRepository] = Depends(_get_repos),
) -> AdminListResponse:
    pending_repo, _ = repos
    docs, total = await pending_repo.paginate(
        filter={"status": status_filter},
        sort=[("created_at", -1)],
        page=page,
        page_size=page_size,
    )
    return AdminListResponse(
        count=total,
        items=[_summarise(d) for d in docs],
    )


@router.get(
    "/admin/contributions/{contribution_id}",
    response_model=AdminContributionDetail,
    summary="Get full contribution detail",
    responses={404: {"description": "Contribution not found"}},
)
async def get_contribution(
    contribution_id: str,
    repos: tuple[PendingContributionRepository, ApprovedContributionRepository] = Depends(_get_repos),
) -> AdminContributionDetail:
    pending_repo, _ = repos
    doc = await pending_repo.find_one({"_id": ObjectId(contribution_id)})
    if doc is None:
        raise HTTPException(status_code=404, detail="Contribution not found")
    return _detail(doc)


@router.post(
    "/admin/contributions/{contribution_id}/approve",
    response_model=AdminActionResponse,
    summary="Approve a contribution (moves to approved collection)",
    responses={404: {"description": "Contribution not found"}},
)
async def approve_contribution(
    contribution_id: str,
    body: AdminActionRequest,
    _gate: None = Depends(admin_required),
    _rl: None = Depends(admin_rate_limit),
    repos: tuple[PendingContributionRepository, ApprovedContributionRepository] = Depends(_get_repos),
    db=Depends(_get_db),
) -> AdminActionResponse:
    pending_repo, approved_repo = repos

    doc = await pending_repo.find_one({"_id": ObjectId(contribution_id)})
    if doc is None:
        raise HTTPException(status_code=404, detail="Contribution not found")

    approved = await pending_repo.approve(contribution_id, body.reviewer)
    if not approved:
        return AdminActionResponse(success=False, message="Contribution not found or already processed")

    await approved_repo.record_approval(
        original_id=contribution_id,
        image_url=doc.get("image_url", ""),
        breed=doc.get("suggested_breed", ""),
        species=doc.get("species", ""),
        verified_by=body.reviewer,
    )

    # ── record dataset version ──────────────────────────────────────
    top = doc.get("top_predictions", [])
    ctype = next((t.get("contribution_type", "") for t in top if "contribution_type" in t), "")
    image_urls = doc.get("image_url", "")
    image_count = len(image_urls.split(",")) if image_urls else 0

    try:
        dv = DatasetVersionService(db)
        await dv.record_approval(
            breed=doc.get("suggested_breed", ""),
            image_count=image_count,
            is_new_breed=(ctype == "new_breed"),
        )
    except Exception:
        logger.exception("Failed to record dataset version", extra={"contribution_id": contribution_id})

    logger.info("Contribution approved", extra={"contribution_id": contribution_id, "reviewer": body.reviewer, "action": "approve"})
    return AdminActionResponse(
        success=True,
        message=f"Contribution '{doc.get('suggested_breed', '')}' approved by {body.reviewer}.",
    )


@router.post(
    "/admin/contributions/{contribution_id}/reject",
    response_model=AdminActionResponse,
    summary="Reject a contribution with a reason",
    responses={404: {"description": "Contribution not found"}},
)
async def reject_contribution(
    contribution_id: str,
    body: AdminActionRequest,
    _gate: None = Depends(admin_required),
    _rl: None = Depends(admin_rate_limit),
    repos: tuple[PendingContributionRepository, ApprovedContributionRepository] = Depends(_get_repos),
) -> AdminActionResponse:
    pending_repo, _ = repos

    rejected = await pending_repo.reject(contribution_id, body.reviewer, body.reason)
    if not rejected:
        raise HTTPException(status_code=404, detail="Contribution not found")

    logger.info("Contribution rejected", extra={"contribution_id": contribution_id, "reviewer": body.reviewer, "reason": body.reason, "action": "reject"})
    return AdminActionResponse(
        success=True,
        message=f"Contribution rejected by {body.reviewer}. Reason recorded.",
    )


@router.post(
    "/admin/contributions/{contribution_id}/request-info",
    response_model=AdminActionResponse,
    summary="Request more information from the contributor",
    responses={404: {"description": "Contribution not found"}},
)
async def request_more_info(
    contribution_id: str,
    body: AdminActionRequest,
    _gate: None = Depends(admin_required),
    _rl: None = Depends(admin_rate_limit),
    repos: tuple[PendingContributionRepository, ApprovedContributionRepository] = Depends(_get_repos),
) -> AdminActionResponse:
    pending_repo, _ = repos

    doc = await pending_repo.find_one({"_id": ObjectId(contribution_id)})
    if doc is None:
        raise HTTPException(status_code=404, detail="Contribution not found")

    now = __import__("datetime").datetime.now(__import__("datetime").timezone.utc)
    await pending_repo.update_one(
        {"_id": ObjectId(contribution_id)},
        {
            "status": "needs_info",
            "reviewed_by": body.reviewer,
            "reviewed_at": now.isoformat(),
            "notes": f"More info requested by {body.reviewer}: {body.reason}",
        },
    )

    logger.info("Contribution more info requested", extra={"contribution_id": contribution_id, "reviewer": body.reviewer, "action": "request_info"})
    return AdminActionResponse(
        success=True,
        message=f"More information requested by {body.reviewer}.",
    )


# ── Retraining endpoints ────────────────────────────────────────────


@router.post(
    "/admin/retrain",
    response_model=RetrainingResponse,
    summary="Run retraining pipeline (dry_run or full)",
    responses={500: {"description": "Retraining failed"}},
)
async def retrain_model(
    body: RetrainingRequest,
    _gate: None = Depends(admin_required),
    _rl: None = Depends(admin_rate_limit),
    db=Depends(_get_db),
) -> RetrainingResponse:
    """Run the retraining pipeline.

    * ``dry_run`` — only a report is returned (no artifacts saved).
    * ``full`` — features regenerated, model trained, version saved in DB
      (but **not** deployed as active — use ``POST /admin/models/{id}/deploy``).
    """
    try:
        svc = RetrainingService(db)
        report = await svc.run(
            mode=body.mode,
            training_config=default_training_config,
            notes=body.notes,
        )
    except Exception as exc:
        logger.exception("Retraining failed", extra={"mode": body.mode})
        return RetrainingResponse(
            success=False,
            message=f"Retraining failed: {exc}",
        )

    return RetrainingResponse(
        success=True,
        message=(
            "Dry-run complete. Review the report below."
            if body.mode == "dry_run"
            else f"Model v{report.get('model_version', '?')} trained and saved. "
                 "Approve deployment via POST /admin/models/{id}/deploy."
        ),
        report=RetrainingReport(**report),
    )


@router.get(
    "/admin/models",
    response_model=ModelVersionListResponse,
    summary="List all trained model versions",
)
async def list_models(
    db=Depends(_get_db),
) -> ModelVersionListResponse:
    repo = ModelVersionRepository(db)
    docs = await repo.list_versions(limit=100)
    items = []
    for d in docs:
        items.append(ModelVersionSummary(
            _id=str(d["_id"]),
            version=d.get("version", ""),
            description=d.get("description", ""),
            kernel=d.get("kernel", ""),
            accuracy=d.get("accuracy"),
            val_accuracy=d.get("val_accuracy"),
            dataset_version=d.get("dataset_version", ""),
            model_size_bytes=d.get("model_size_bytes"),
            classes=d.get("classes", []),
            is_active=d.get("is_active", False),
            created_at=str(d.get("created_at", "")),
        ))
    return ModelVersionListResponse(count=len(items), items=items)


@router.post(
    "/admin/models/{model_id}/deploy",
    response_model=DeployResponse,
    summary="Approve a model version as the active (production) model",
    responses={404: {"description": "Model not found"}},
)
async def deploy_model(
    model_id: str,
    body: DeployRequest,
    _gate: None = Depends(admin_required),
    _rl: None = Depends(admin_rate_limit),
    db=Depends(_get_db),
) -> DeployResponse:
    """Set a previously-trained model as the active production model.

    This is the **admin approval gate** — models are never auto-deployed.
    """
    repo = ModelVersionRepository(db)
    doc = await repo.find_one({"_id": ObjectId(model_id)})
    if doc is None:
        raise HTTPException(status_code=404, detail="Model version not found")

    await repo.set_active(model_id)

    logger.info("Model deployed as active", extra={
        "version": doc.get("version", "?"),
        "reviewer": body.reviewer,
        "action": "deploy",
    })
    return DeployResponse(
        success=True,
        message=f"Model v{doc.get('version', '?')} deployed as active by {body.reviewer}.",
        version=doc.get("version", ""),
    )
