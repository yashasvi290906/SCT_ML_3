from urllib.parse import unquote

from fastapi import APIRouter, HTTPException, Query

from app.schemas.breed import BreedDetail, BreedListResponse, BreedSummary
from app.services.analytics import analytics
from app.services.breed_knowledge import BreedKnowledgeService

router = APIRouter(tags=["Breeds"])

_knowledge: BreedKnowledgeService | None = None


def _get_knowledge() -> BreedKnowledgeService:
    global _knowledge
    if _knowledge is None:
        _knowledge = BreedKnowledgeService()
    return _knowledge


@router.get("/breeds", response_model=BreedListResponse, summary="List all breeds")
def list_breeds():
    svc = _get_knowledge()
    return BreedListResponse(count=svc.breed_count, breeds=svc.list_breeds())


@router.get(
    "/breed/{name}",
    response_model=BreedDetail,
    summary="Get breed details",
    responses={404: {"description": "Breed not found"}},
)
def get_breed(name: str):
    svc = _get_knowledge()
    detail = svc.get_breed(unquote(name))
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Breed '{name}' not found")
    analytics.record_breed_search(query=name, result_count=1 if detail else 0)
    return detail


@router.post("/breeds/search", response_model=list[BreedDetail], summary="Search breeds")
def search_breeds(
    query: str = "",
    limit: int = Query(default=20, ge=1, le=100),
):
    svc = _get_knowledge()
    results = svc.search_breed(query=query, limit=limit)
    analytics.record_breed_search(query=query, result_count=len(results))
    return results
