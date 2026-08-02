"""Error envelope for the versioned API."""

from typing import Literal

from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    code: str = Field(..., description="Machine-readable error code (e.g. invalid_image)")
    message: str = Field(..., description="Human-readable error message")


class ErrorResponse(BaseModel):
    success: Literal[False] = Field(False, description="Always false for errors")
    error: ErrorDetail = Field(..., description="Structured error information")
