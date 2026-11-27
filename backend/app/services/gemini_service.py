"""Gemini Service Module.

Provides integration with Google Gemini API using the official google-genai SDK.
Encapsulates model verification, content generation, and structured error handling.
NEVER exposes, logs, or prints the API key.
"""

import logging
from typing import Any, Dict, Optional
from google import genai
from google.genai import errors, types

from backend.app.config import get_settings, Settings

logger = logging.getLogger(__name__)


class GeminiServiceError(Exception):
    """Base exception for Gemini service operations."""

    def __init__(self, message: str, status_code: int = 500, error_code: str = "GEMINI_ERROR"):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code


class GeminiNotConfiguredError(GeminiServiceError):
    """Raised when the Gemini API key is missing or set to placeholder."""

    def __init__(self):
        super().__init__(
            message="Gemini API key is not configured. Please set a valid GEMINI_API_KEY in your local .env file.",
            status_code=503,
            error_code="GEMINI_NOT_CONFIGURED",
        )


class GeminiService:
    """Service wrapper for Google GenAI SDK operations."""

    def __init__(self, settings: Optional[Settings] = None):
        self._settings = settings or get_settings()
        self._client: Optional[genai.Client] = None

    @property
    def is_configured(self) -> bool:
        """Check if Gemini service has a valid API key configured."""
        return self._settings.is_gemini_configured

    @property
    def default_model(self) -> str:
        """Return the default configured model name."""
        return self._settings.gemini_model

    def _get_client(self) -> genai.Client:
        """Initialize or return the cached genai.Client instance."""
        if not self.is_configured:
            raise GeminiNotConfiguredError()

        if self._client is None:
            self._client = genai.Client(api_key=self._settings.gemini_api_key)
        return self._client

    def _normalize_model_name(self, model_name: Optional[str]) -> str:
        """Normalize model name for API calls (e.g. ensure 'gemini-2.5-flash')."""
        target = (model_name or self.default_model).strip()
        # Remove any leading 'models/' if provided by the user
        if target.startswith("models/"):
            target = target[len("models/"):]
        return target

    def check_model_availability(self, model_name: Optional[str] = None) -> Dict[str, Any]:
        """Verify if the selected model exists and is accessible with current credentials.

        Returns:
            Dict containing availability status, model metadata, or detailed error diagnostics.
        """
        if not self.is_configured:
            return {
                "available": False,
                "error": "Gemini API key is not configured in .env",
                "error_code": "NOT_CONFIGURED",
                "masked_key": self._settings.masked_gemini_api_key,
            }

        target_model = self._normalize_model_name(model_name)

        try:
            client = self._get_client()
            # Attempt to retrieve model metadata via models.get
            model_info = client.models.get(model=target_model)
            return {
                "available": True,
                "model": target_model,
                "display_name": getattr(model_info, "display_name", target_model),
                "supported_generation_methods": getattr(model_info, "supported_generation_methods", []),
                "masked_key": self._settings.masked_gemini_api_key,
            }
        except errors.ClientError as exc:
            logger.error("Gemini ClientError during model check: %s", exc.message if hasattr(exc, "message") else str(exc))
            return {
                "available": False,
                "model": target_model,
                "error": "Invalid API key, permission denied, or model not found.",
                "details": str(exc),
                "error_code": "CLIENT_ERROR",
                "status_code": getattr(exc, "code", 400),
            }
        except errors.ServerError as exc:
            logger.error("Gemini ServerError during model check: %s", str(exc))
            return {
                "available": False,
                "model": target_model,
                "error": "Gemini service temporarily unavailable (Server error).",
                "details": str(exc),
                "error_code": "SERVER_ERROR",
                "status_code": getattr(exc, "code", 503),
            }
        except errors.APIError as exc:
            logger.error("Gemini APIError during model check: %s", str(exc))
            return {
                "available": False,
                "model": target_model,
                "error": "Gemini API error occurred.",
                "details": str(exc),
                "error_code": "API_ERROR",
                "status_code": getattr(exc, "code", 500),
            }
        except Exception as exc:
            logger.error("Unexpected error during Gemini model check: %s", str(exc))
            return {
                "available": False,
                "model": target_model,
                "error": f"Failed to connect to Gemini API: {type(exc).__name__}",
                "details": str(exc),
                "error_code": "CONNECTION_ERROR",
                "status_code": 500,
            }

    def generate_text(
        self,
        prompt: str,
        model_name: Optional[str] = None,
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Generate text using the Gemini model.

        Args:
            prompt: Text prompt to send to Gemini.
            model_name: Optional override for the model to use.
            system_instruction: Optional system instruction guiding model behavior.
            temperature: Optional sampling temperature (0.0 to 2.0).

        Returns:
            Dict containing generation result, model name, and metadata.

        Raises:
            GeminiServiceError: If generation fails due to API, quota, network or config error.
        """
        if not self.is_configured:
            raise GeminiNotConfiguredError()

        if not prompt or not prompt.strip():
            raise GeminiServiceError("Prompt cannot be empty.", status_code=400, error_code="INVALID_PROMPT")

        target_model = self._normalize_model_name(model_name)

        try:
            client = self._get_client()

            config_kwargs: Dict[str, Any] = {}
            if system_instruction:
                config_kwargs["system_instruction"] = system_instruction
            if temperature is not None:
                config_kwargs["temperature"] = temperature

            call_kwargs: Dict[str, Any] = {
                "model": target_model,
                "contents": prompt,
            }
            if config_kwargs:
                call_kwargs["config"] = types.GenerateContentConfig(**config_kwargs)

            try:
                response = client.models.generate_content(**call_kwargs)
            except errors.ClientError as exc:
                # If model is retired or unavailable to this key, attempt fallback to gemini-3.5-flash-lite
                if exc.code == 404 and target_model != "gemini-3.5-flash-lite":
                    logger.warning(
                        "Model '%s' not available (404). Falling back to 'gemini-3.5-flash-lite'.",
                        target_model,
                    )
                    call_kwargs["model"] = "gemini-3.5-flash-lite"
                    target_model = "gemini-3.5-flash-lite"
                    response = client.models.generate_content(**call_kwargs)
                else:
                    raise

            response_text = getattr(response, "text", "")
            return {
                "success": True,
                "model": target_model,
                "text": response_text,
            }
        except errors.ClientError as exc:
            code = getattr(exc, "code", 400)
            msg = str(exc)
            if "quota" in msg.lower() or code == 429:
                raise GeminiServiceError("Gemini API quota exceeded or rate limited.", status_code=429, error_code="QUOTA_EXCEEDED")
            if "key" in msg.lower() or code in (401, 403):
                raise GeminiServiceError("Invalid Gemini API key or unauthorized access.", status_code=401, error_code="UNAUTHORIZED")
            raise GeminiServiceError(f"Gemini client request error: {msg}", status_code=code, error_code="CLIENT_ERROR")
        except errors.ServerError as exc:
            raise GeminiServiceError("Gemini server is temporarily unavailable. Please retry later.", status_code=503, error_code="SERVER_ERROR")
        except errors.APIError as exc:
            raise GeminiServiceError(f"Gemini API error: {str(exc)}", status_code=500, error_code="API_ERROR")
        except Exception as exc:
            raise GeminiServiceError(f"Network or connection error communicating with Gemini: {str(exc)}", status_code=500, error_code="NETWORK_ERROR")


def get_gemini_service() -> GeminiService:
    """Dependency injection provider for GeminiService."""
    return GeminiService()

