from pydantic import BaseModel, Field


class RootResponse(BaseModel):
    message: str = Field(..., description="Welcome message")
    version: str = Field(..., description="Current API version")
    environment: str = Field(..., description="Runtime environment")


class HealthResponse(BaseModel):
    status: str = Field("healthy", description="Service health status")


class StartupValidation(BaseModel):
    model_config = {"protected_namespaces": ()}

    status: str = Field(..., description="Overall validation status: pass / fail / degraded")
    model_loaded: bool = Field(False, description="Whether the ML model is loaded")
    database_connected: bool = Field(False, description="Whether MongoDB is connected")
    model_version: str = Field("", description="Loaded model version")
    database_name: str = Field("", description="Configured database name")
    environment: str = Field("", description="Runtime environment")
    checks: list[dict] = Field(default_factory=list, description="Individual check results")


class VersionResponse(BaseModel):
    name: str = Field(..., description="Application name")
    version: str = Field(..., description="Current API version")
    description: str = Field(..., description="Application description")
    environment: str = Field(..., description="Runtime environment")
