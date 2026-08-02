from pydantic import BaseModel, Field

from app.schemas.breed import BreedDetail


class BreedComparisonItem(BaseModel):
    breed: str = Field(..., description="Breed name")
    details: BreedDetail = Field(..., description="Full breed details")


class BreedComparisonResponse(BaseModel):
    breeds: list[BreedComparisonItem] = Field(..., description="Side-by-side breed details")
    shared_traits: list[str] = Field(default_factory=list, description="Traits common to all compared breeds")
