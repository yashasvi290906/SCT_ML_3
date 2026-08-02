from pydantic import BaseModel, Field
from fastapi import APIRouter, HTTPException

from app.schemas.comparison import BreedComparisonItem, BreedComparisonResponse
from app.services.breed_knowledge import BreedKnowledgeService

router = APIRouter(tags=["Comparison"])

_knowledge: BreedKnowledgeService | None = None


def _get_knowledge() -> BreedKnowledgeService:
    global _knowledge
    if _knowledge is None:
        _knowledge = BreedKnowledgeService()
    return _knowledge


class CompareRequest(BaseModel):
    breeds: list[str] = Field(..., min_length=2, max_length=10, description="Breed names to compare")


@router.post(
    "/compare",
    response_model=BreedComparisonResponse,
    summary="Compare breed traits side-by-side",
)
def compare(body: CompareRequest):
    svc = _get_knowledge()
    data, shared = svc.compare_breeds(body.breeds)
    if not data:
        raise HTTPException(status_code=404, detail="None of the specified breeds were found")
    return BreedComparisonResponse(
        breeds=[BreedComparisonItem(**item) for item in data],
        shared_traits=shared,
    )
