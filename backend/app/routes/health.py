"""Health Check Endpoints.

Provides system liveness and basic diagnostics.
"""

from datetime import datetime, timezone
import sys
from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from backend.app.config import get_settings, Settings

router = APIRouter(tags=["Health"])


class HealthResponse(BaseModel):
    """Schema for health-check response."""

    status: str = Field(default="healthy", description="Current service health status")
    timestamp: str = Field(description="ISO 8601 UTC timestamp")
    environment: str = Field(description="Deployment environment (development, production)")
    python_version: str = Field(description="Active Python runtime version")
    version: str = Field(default="0.1.0", description="API version")
    gemini_configured: bool = Field(description="Whether a valid Gemini API key is configured")


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check probe",
    description="Returns service liveness, environment details, and configuration status.",
)
async def get_health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Check health and diagnostic status of the application."""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now(timezone.utc).isoformat(),
        environment=settings.app_env,
        python_version=sys.version.split()[0],
        version="0.1.0",
        gemini_configured=settings.is_gemini_configured,
    )

