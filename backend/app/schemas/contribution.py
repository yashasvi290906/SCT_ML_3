from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ContributionRequest(BaseModel):
    contribution_type: Literal["existing_breed", "new_breed"] = Field(
        ..., description="Whether adding to an existing breed or suggesting a new one"
    )
    breed_name: str = Field(
        ..., min_length=1, max_length=100, description="Existing breed name or proposed new breed name"
    )
    species: Literal["cat", "dog"] = Field(
        ..., description="Species (cat or dog)"
    )
    origin: str | None = Field(
        None, max_length=200, description="Country or region of origin (new breed only)"
    )
    description: str | None = Field(
        None, max_length=2000, description="Description of the breed or sample (new breed only)"
    )
    notes: str | None = Field(
        None, max_length=1000, description="Additional notes from the contributor"
    )

    @field_validator("origin")
    @classmethod
    def origin_required_for_new_breed(cls, v: str | None, info) -> str | None:
        if info.data.get("contribution_type") == "new_breed" and not v:
            raise ValueError("Origin is required when suggesting a new breed")
        return v

    @field_validator("description")
    @classmethod
    def description_required_for_new_breed(cls, v: str | None, info) -> str | None:
        if info.data.get("contribution_type") == "new_breed" and not v:
            raise ValueError("Description is required when suggesting a new breed")
        return v


class DuplicateCandidate(BaseModel):
    breed_name: str = Field(..., description="Name of the existing breed")
    species: str = Field(..., description="Species of the existing breed")
    name_score: float = Field(..., ge=0.0, le=1.0, description="Name similarity score")
    species_score: float = Field(..., ge=0.0, le=1.0, description="Species match score")
    image_score: float = Field(..., ge=0.0, le=1.0, description="Image similarity score (placeholder)")
    total_score: float = Field(..., ge=0.0, le=1.0, description="Weighted total similarity")


class ContributionResponse(BaseModel):
    success: bool = Field(..., description="Whether the contribution was accepted")
    message: str = Field(..., description="Human-readable result message")
    contribution_id: str | None = Field(None, description="Unique contribution identifier")
    possible_duplicates: list[DuplicateCandidate] = Field(
        default_factory=list,
        description="Similar existing breeds detected (empty when none found)",
    )
