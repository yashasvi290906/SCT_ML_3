from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class AdminContributionSummary(BaseModel):
    id: str = Field(..., alias="_id", description="Contribution ID")
    contribution_type: str = Field("", description="existing_breed or new_breed")
    breed_name: str = Field("", description="Suggested breed name")
    species: str = Field("", description="cat or dog")
    status: str = Field("", description="pending / approved / rejected / needs_info")
    image_count: int = Field(0, description="Number of images attached")
    created_at: str | None = Field(None, description="ISO 8601 creation timestamp")


class AdminContributionDetail(BaseModel):
    id: str = Field(..., alias="_id", description="Contribution ID")
    contribution_type: str = Field("", description="existing_breed or new_breed")
    breed_name: str = Field("", description="Suggested breed name")
    species: str = Field("", description="cat or dog")
    origin: str = Field("", description="Country of origin (new breeds)")
    description: str = Field("", description="Breed description (new breeds)")
    notes: str = Field("", description="Contributor notes")
    image_urls: list[str] = Field(default_factory=list, description="Image paths")
    status: str = Field("", description="pending / approved / rejected / needs_info")
    force: bool = Field(False, description="Whether user bypassed duplicate check")
    contributor_ip: str = Field("", description="IP address of the contributor")
    reviewed_by: str | None = Field(None, description="Admin who reviewed this")
    reviewed_at: str | None = Field(None, description="ISO 8601 review timestamp")
    created_at: str | None = Field(None, description="ISO 8601 creation timestamp")


class AdminActionRequest(BaseModel):
    reviewer: str = Field(..., min_length=1, max_length=100, description="Admin identity (name or email)")
    reason: str = Field("", max_length=2000, description="Reason for the action")


class AdminActionResponse(BaseModel):
    success: bool = Field(..., description="Whether the action succeeded")
    message: str = Field(..., description="Human-readable result message")


class AdminListResponse(BaseModel):
    count: int = Field(..., description="Total matching contributions")
    items: list[AdminContributionSummary] = Field(..., description="Contribution list")
