"""API Routes Package."""

from backend.app.routes.health import router as health_router
from backend.app.routes.gemini import router as gemini_router
from backend.app.routes.documents import router as documents_router
from backend.app.routes.search import router as search_router
from backend.app.routes.rag import router as rag_router
from backend.app.routes.chat import router as chat_router
from backend.app.routes.evaluation import router as evaluation_router

__all__ = [
    "health_router",
    "gemini_router",
    "documents_router",
    "search_router",
    "rag_router",
    "chat_router",
    "evaluation_router",
]
