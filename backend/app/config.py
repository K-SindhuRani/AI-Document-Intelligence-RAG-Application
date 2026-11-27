"""Application Configuration Module.

Loads and validates environment variables securely using Pydantic Settings.
Never prints or logs raw secrets such as API keys.
"""

from functools import lru_cache
from pathlib import Path
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Locate project root (two levels up from backend/app)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ENV_FILE_PATH = PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    """Application settings schema backed by environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Gemini API Settings
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_MODEL")

    # Backend Application Settings
    app_env: str = Field(default="development", alias="APP_ENV")
    app_host: str = Field(default="0.0.0.0", alias="APP_HOST")
    app_port: int = Field(default=8000, alias="APP_PORT")
    debug: bool = Field(default=True, alias="DEBUG")

    # Storage Paths
    data_dir: Path = Field(default=PROJECT_ROOT / "data", alias="DATA_DIR")
    vectorstore_dir: Path = Field(default=PROJECT_ROOT / "vectorstore", alias="VECTORSTORE_DIR")
    upload_dir: Path = Field(default=PROJECT_ROOT / "data" / "uploads", alias="UPLOAD_DIR")

    # Document Ingestion & Chunking Parameters
    max_upload_size_bytes: int = Field(default=10 * 1024 * 1024, alias="MAX_UPLOAD_SIZE_BYTES")  # 10 MB
    chunk_size: int = Field(default=1000, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=200, alias="CHUNK_OVERLAP")

    # Vector Storage & Gemini Embeddings Settings
    gemini_embedding_model: str = Field(default="gemini-embedding-2", alias="GEMINI_EMBEDDING_MODEL")
    embedding_dimension: int = Field(default=768, alias="EMBEDDING_DIMENSION")
    chroma_persist_directory: Path = Field(default=PROJECT_ROOT / "vectorstore", alias="CHROMA_PERSIST_DIRECTORY")
    chroma_collection_name: str = Field(default="document_chunks", alias="CHROMA_COLLECTION_NAME")
    embedding_batch_size: int = Field(default=32, alias="EMBEDDING_BATCH_SIZE")

    # LangGraph Agent & Conversational Memory Settings
    conversation_db_path: Path = Field(default=PROJECT_ROOT / "data" / "conversations.db", alias="CONVERSATION_DB_PATH")
    checkpoint_db_path: Path = Field(default=PROJECT_ROOT / "data" / "checkpoints.db", alias="CHECKPOINT_DB_PATH")
    relevance_distance_threshold: float = Field(default=0.85, alias="RELEVANCE_DISTANCE_THRESHOLD")
    max_conversation_history_turns: int = Field(default=6, alias="MAX_CONVERSATION_HISTORY_TURNS")
    max_agent_retries: int = Field(default=1, alias="MAX_AGENT_RETRIES")

    @property
    def is_gemini_configured(self) -> bool:
        """Check whether a non-placeholder Gemini API key is configured."""
        placeholder_values = {
            "",
            "your_gemini_api_key_here",
            "your_api_key_here",
            "placeholder",
        }
        return bool(self.gemini_api_key and self.gemini_api_key.strip().lower() not in placeholder_values)

    @property
    def masked_gemini_api_key(self) -> str:
        """Return masked key for safe diagnostic logging (e.g., 'AIza...3xYz')."""
        if not self.is_gemini_configured:
            return "NOT_CONFIGURED"
        clean = self.gemini_api_key.strip()
        if len(clean) <= 8:
            return "********"
        return f"{clean[:4]}...{clean[-4:]}"


@lru_cache()
def get_settings() -> Settings:
    """Retrieve cached application settings instance."""
    return Settings()

