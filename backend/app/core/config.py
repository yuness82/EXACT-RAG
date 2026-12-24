from functools import lru_cache
from typing import Literal
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_name: str = "EXACT-RAG"
    app_env: str = "development"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: str = "http://localhost:3000,http://localhost:5173"

    # Database
    database_url: str = "sqlite:///./exactrag.db"

    # Vector Store (Qdrant)
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "exact_rag_chunks"
    qdrant_in_memory: bool = True

    # Language Model
    llm_provider: Literal["ollama", "vllm", "openai_compatible", "mock"] = "mock"
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "ollama"
    llm_model: str = "qwen2.5:7b"
    llm_temperature: float = 0.1
    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 2

    # Embeddings & Reranker
    embedding_provider: Literal[
        "sentence_transformers", "openai_compatible", "ollama", "local_tfidf"
    ] = "local_tfidf"
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 384
    embedding_base_url: str = "http://localhost:11434/v1"
    embedding_api_key: str = ""

    reranker_provider: Literal["cross_encoder", "heuristic_overlap", "none"] = (
        "heuristic_overlap"
    )
    reranker_model: str = "BAAI/bge-reranker-v2-m3"

    # Defeasibility-Obligation Controller Budgets
    default_max_iterations: int = Field(default=6, ge=1, le=50)
    default_max_retrieval_calls: int = Field(default=18, ge=1, le=100)
    default_max_tokens: int = Field(default=24000, ge=500)
    default_timeout_seconds: float = Field(default=90.0, ge=1.0)
    critical_risk_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    remaining_risk_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    max_obligations_per_rule: int = Field(default=4, ge=1, le=12)
    max_retrieved_chunks: int = Field(default=8, ge=1, le=50)

    # Security & Access Control
    enable_auth: bool = False
    api_auth_token: str = "change-me-in-production"
    default_access_scope: str = "public"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
