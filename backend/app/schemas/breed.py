from pydantic import BaseModel, Field


class BreedDetail(BaseModel):
    name: str = Field(..., description="Breed name")
    species: str = Field(..., description="Species (cat / dog)")
    origin: str = Field(..., description="Country or region of origin")
    country: str = Field(..., description="Country of origin")
    lifespan: str = Field(..., description="Typical lifespan range")
    weight: str = Field(..., description="Typical weight range")
    height: str = Field(..., description="Typical height range")
    coat_type: str = Field(..., description="Coat type and texture")
    temperament: str = Field(..., description="Typical temperament traits")
    energy_level: str = Field(..., description="Energy level (low / medium / high)")
    trainability: str = Field(..., description="Trainability (low / medium / high)")
    exercise_needs: str = Field(..., description="Exercise requirements")
    grooming_needs: str = Field(..., description="Grooming requirements")
    health_issues: str = Field(..., description="Common health issues")
    diet: str = Field(..., description="Dietary recommendations")
    climate_suitability: str = Field(..., description="Preferred climate")
    apartment_friendly: bool = Field(..., description="Suitable for apartment living")
    good_with_children: bool = Field(..., description="Good with children")
    good_with_other_pets: bool = Field(..., description="Good with other pets")
    interesting_facts: str = Field(..., description="Notable breed facts")
    similar_breeds: list[str] = Field(..., description="Similar breed names")


class BreedSummary(BaseModel):
    name: str = Field(..., description="Breed name")
    species: str = Field(..., description="Species (cat / dog)")
    origin: str = Field(..., description="Country or region of origin")


class BreedListResponse(BaseModel):
    count: int = Field(..., description="Total number of breeds returned")
    breeds: list[BreedSummary] = Field(..., description="List of available breeds")


class BreedSearchRequest(BaseModel):
    query: str = Field("", description="Search query (matches name, temperament, origin)")
    species: str | None = Field(None, description="Filter by species (cat / dog)")
    energy_level: str | None = Field(None, description="Filter by energy level")
    trainability: str | None = Field(None, description="Filter by trainability")
    apartment_friendly: bool | None = Field(None, description="Filter by apartment suitability")
    good_with_children: bool | None = Field(None, description="Filter by child-friendliness")
    good_with_other_pets: bool | None = Field(None, description="Filter by pet-friendliness")
    limit: int = Field(20, ge=1, le=100, description="Maximum results to return")
