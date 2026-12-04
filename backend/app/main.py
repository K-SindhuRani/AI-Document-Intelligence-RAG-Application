"""AI Document Intelligence - Main FastAPI Application.

Entry point for the backend service. Configures middleware, routers,
and application lifecycle hooks.
"""

from contextlib import asynccontextmanager
import logging
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.config import get_settings
from backend.app.routes.health import router as health_router
from backend.app.routes.gemini import router as gemini_router
from backend.app.routes.documents import router as documents_router
from backend.app.routes.search import router as search_router
from backend.app.routes.rag import router as rag_router
from backend.app.routes.chat import router as chat_router
from backend.app.routes.evaluation import router as evaluation_router

# Configure basic logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("document_intelligence")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup and shutdown routines."""
    settings = get_settings()
    logger.info("Initializing AI Document Intelligence Backend...")
    logger.info("Environment: %s", settings.app_env)
    logger.info("Configured Gemini Model: %s", settings.gemini_model)
    logger.info("Gemini API Key configured: %s", settings.is_gemini_configured)

    # Ensure all required storage directories exist (critical on Render free tier
    # where paths like /tmp/data are created fresh on each container start).
    for directory in [
        settings.data_dir,
        settings.upload_dir,
        settings.vectorstore_dir,
        settings.chroma_persist_directory,
        settings.conversation_db_path.parent,
        settings.checkpoint_db_path.parent,
    ]:
        try:
            directory.mkdir(parents=True, exist_ok=True)
            logger.info("Storage directory ready: %s", directory)
        except Exception as exc:
            logger.warning("Could not create directory %s: %s", directory, exc)

    yield
    logger.info("Shutting down AI Document Intelligence Backend...")


def create_application() -> FastAPI:
    """Factory function to build and configure the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title="AI Document Intelligence & Research Assistant API",
        description=(
            "Robust backend for document parsing, semantic search, and "
            "Retrieval-Augmented Generation (RAG) powered by Google Gemini and ChromaDB."
        ),
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # Enable CORS for frontend integration (override via ALLOWED_ORIGINS comma-separated env var)
    raw_origins = os.getenv("ALLOWED_ORIGINS", "*").strip()
    allowed_origins = [o.strip().rstrip("/") for o in raw_origins.split(",") if o.strip()] or ["*"]
    is_wildcard = "*" in allowed_origins

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=not is_wildcard,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register API routers
    app.include_router(health_router)
    app.include_router(gemini_router, prefix="/api/v1")
    app.include_router(documents_router, prefix="/api/v1")
    app.include_router(search_router, prefix="/api/v1")
    app.include_router(rag_router, prefix="/api/v1")
    app.include_router(chat_router, prefix="/api/v1")
    app.include_router(evaluation_router, prefix="/api/v1")

    @app.get("/", tags=["Root"])
    async def root():
        """Root endpoint returning API overview and quick links."""
        return {
            "name": "AI Document Intelligence & Research Assistant API",
            "version": "0.1.0",
            "status": "online",
            "documentation": "/docs",
            "health_check": "/health",
            "gemini_status": "/api/v1/gemini/status",
            "document_upload": "/api/v1/documents/upload",
            "semantic_search": "/api/v1/search",
            "rag_ask": "/api/v1/rag/ask",
            "agentic_chat": "/api/v1/chat",
            "evaluation": "/api/v1/evaluation/evaluate",
        }

    return app


app = create_application()

if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "backend.app.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.debug,
    )

