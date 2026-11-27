"""Gemini Integration Endpoints.

Handles model status probes and connectivity testing.
"""

from typing import Any, Dict, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from backend.app.config import get_settings, Settings
from backend.app.services.gemini_service import (
    GeminiService,
    get_gemini_service,
    GeminiNotConfiguredError,
    GeminiServiceError,
)

router = APIRouter(prefix="/gemini", tags=["Gemini"])


class GeminiTestRequest(BaseModel):
    """Schema for Gemini test generation request."""

    prompt: str = Field(
        default="Respond with: 'Gemini connectivity verified successfully.'",
        description="Prompt to send to Gemini",
    )
    model: Optional[str] = Field(
        default=None,
        description="Optional model override. Defaults to configured GEMINI_MODEL",
    )


class GeminiTestResponse(BaseModel):
    """Schema for Gemini test generation response."""

    success: bool
    model: str
    response_text: str


class GeminiStatusResponse(BaseModel):
    """Schema for Gemini model availability status."""

    configured: bool
    masked_key: str
    model: str
    available: bool
    details: Optional[Dict[str, Any]] = None


@router.get(
    "/status",
    response_model=GeminiStatusResponse,
    summary="Check Gemini configuration and model availability",
)
async def check_gemini_status(
    settings: Settings = Depends(get_settings),
    service: GeminiService = Depends(get_gemini_service),
) -> GeminiStatusResponse:
    """Probe whether Gemini API key is configured and verify model accessibility."""
    if not settings.is_gemini_configured:
        return GeminiStatusResponse(
            configured=False,
            masked_key="NOT_CONFIGURED",
            model=settings.gemini_model,
            available=False,
            details={"error": "GEMINI_API_KEY is not configured in .env"},
        )

    check_result = service.check_model_availability()
    return GeminiStatusResponse(
        configured=True,
        masked_key=settings.masked_gemini_api_key,
        model=settings.gemini_model,
        available=check_result.get("available", False),
        details=check_result,
    )


@router.post(
    "/test",
    response_model=GeminiTestResponse,
    summary="Test Gemini prompt generation",
    responses={
        503: {"description": "Gemini API key not configured or model unavailable"},
        429: {"description": "Gemini API rate limit or quota exceeded"},
        400: {"description": "Bad prompt request or client error"},
    },
)
async def test_gemini_generation(
    request: GeminiTestRequest,
    service: GeminiService = Depends(get_gemini_service),
) -> GeminiTestResponse:
    """Send a test prompt to Gemini to verify end-to-end LLM connectivity."""
    try:
        result = service.generate_text(prompt=request.prompt, model_name=request.model)
        return GeminiTestResponse(
            success=True,
            model=result.get("model", ""),
            response_text=result.get("text", "").strip(),
        )
    except GeminiNotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "Gemini Not Configured",
                "message": exc.message,
                "action": "Set GEMINI_API_KEY in your local .env file",
            },
        )
    except GeminiServiceError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={
                "error": exc.error_code,
                "message": exc.message,
            },
        )

