"""Tests for FastAPI Health and Root Endpoints."""

import pytest
from unittest.mock import patch
from starlette.testclient import TestClient

from backend.app.main import app
from backend.app.config import Settings

client = TestClient(app)


def test_root_endpoint():
    """Test that the root endpoint returns 200 OK and valid links."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert data["version"] == "0.1.0"
    assert "/health" in data["health_check"]


def test_health_endpoint():
    """Test that /health returns healthy status and metadata."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "timestamp" in data
    assert "python_version" in data
    assert data["version"] == "0.1.0"
    assert isinstance(data["gemini_configured"], bool)


def test_gemini_status_unconfigured():
    """Test that /api/v1/gemini/status gracefully reports unconfigured state."""
    response = client.get("/api/v1/gemini/status")
    assert response.status_code == 200
    data = response.json()
    assert "configured" in data
    assert "masked_key" in data
    assert "model" in data


def test_gemini_test_endpoint_unconfigured():
    """Test that /api/v1/gemini/test returns 503 when API key is missing.

    Uses dependency override so this test is environment-independent and
    does not depend on whether a real API key is present in .env.
    """
    from backend.app.services.gemini_service import GeminiService, get_gemini_service

    unconfigured_settings = Settings(GEMINI_API_KEY="")
    unconfigured_service = GeminiService(settings=unconfigured_settings)

    app.dependency_overrides[get_gemini_service] = lambda: unconfigured_service
    try:
        response = client.post("/api/v1/gemini/test", json={"prompt": "Hello"})
        assert response.status_code == 503
        detail = response.json()["detail"]
        assert detail["error"] == "Gemini Not Configured"
    finally:
        app.dependency_overrides.pop(get_gemini_service, None)

