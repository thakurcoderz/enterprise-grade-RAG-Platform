"""Centralized, environment-driven configuration.

All settings are loaded from environment variables (or a local ``.env`` file) using
``pydantic-settings``. Nested provider configs use the ``__`` delimiter, e.g.
``RAG_OPENROUTER__API_KEY``. Settings are validated once at startup and injected
everywhere via :func:`get_settings`.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class OpenRouterSettings(BaseModel):
    """OpenRouter is used for both chat completions and embeddings (OpenAI-compatible)."""

    api_key: str = Field(default="", description="OpenRouter API key.")
    base_url: str = "https://openrouter.ai/api/v1"
    generation_model: str = "anthropic/claude-sonnet-4.5"
    embedding_model: str = "openai/text-embedding-3-large"
    embedding_dim: int = 3072
    timeout_seconds: float = 30.0
    max_retries: int = 3


class PineconeSettings(BaseModel):
    api_key: str = Field(default="", description="Pinecone API key.")
    index_name: str = "rag-platform"
    cloud: str = "aws"
    region: str = "us-east-1"
    # Hybrid sparse-dense search requires the dotproduct metric.
    metric: Literal["dotproduct", "cosine", "euclidean"] = "dotproduct"


class PostgresSettings(BaseModel):
    dsn: str = "postgresql+asyncpg://rag:rag@localhost:5432/rag"


class RedisSettings(BaseModel):
    url: str = "redis://localhost:6379/0"
    default_ttl_seconds: int = 3600
    # Master switch for the caching layer (PRD §4.7). When false, no cache is wired and
    # every query/embedding hits the provider directly.
    enabled: bool = True
    # Per-cache TTLs; fall back to default_ttl_seconds when None.
    embedding_ttl_seconds: int = 86_400  # embeddings are immutable per (model, text)
    response_ttl_seconds: int = 900  # answers are corpus-version-keyed, but bound staleness


class RetrievalSettings(BaseModel):
    top_k: int = 50
    rerank_top_n: int = 8
    dense_weight: float = Field(default=0.7, ge=0.0, le=1.0)
    confidence_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    # Enable the BM25 sparse leg of hybrid retrieval.
    enable_sparse: bool = True
    # Cross-encoder model for reranking; None falls back to identity (retrieval order).
    reranker_model: str | None = None


class OtelSettings(BaseModel):
    exporter_otlp_endpoint: str = "http://localhost:4317"
    service_name: str = "rag-platform"


class CorsSettings(BaseModel):
    """Cross-Origin Resource Sharing — required for a browser front end to call the API.

    ``allow_origins`` is empty by default (no cross-origin access). Set it to the exact
    origins of your front end, e.g. ``["http://localhost:3000"]`` via
    ``RAG_CORS__ALLOW_ORIGINS='["http://localhost:3000"]'``. Wildcard origins are
    intentionally not combined with credentials.
    """

    allow_origins: list[str] = Field(default_factory=list)
    allow_credentials: bool = True
    allow_methods: list[str] = Field(default_factory=lambda: ["*"])
    allow_headers: list[str] = Field(default_factory=lambda: ["*"])


class SecuritySettings(BaseModel):
    """Auth + RBAC (PRD §4.10). Tenant and access scope come from a verified principal."""

    # Secure by default. Set false ONLY for local dev: requests then run as a dev admin.
    auth_required: bool = True
    # HMAC secret for signing/verifying bearer tokens; required when auth_required.
    token_secret: str = Field(default="", repr=False)
    token_ttl_seconds: int = 3600
    # Role that may set document access_policy / trust_score at ingest time.
    editor_role: str = "editor"
    # Role granting cross-policy read (no document-level access filtering).
    admin_role: str = "admin"
    # Dev/demo only: enable POST /auth/dev-token to self-issue tokens (no IdP). MUST stay
    # false in production — it lets a caller mint any tenant/role principal.
    allow_dev_token: bool = False


class Settings(BaseSettings):
    """Top-level application settings."""

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: Literal["development", "staging", "production"] = "development"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    openrouter: OpenRouterSettings = Field(default_factory=OpenRouterSettings)
    pinecone: PineconeSettings = Field(default_factory=PineconeSettings)
    postgres: PostgresSettings = Field(default_factory=PostgresSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    otel: OtelSettings = Field(default_factory=OtelSettings)
    security: SecuritySettings = Field(default_factory=SecuritySettings)
    cors: CorsSettings = Field(default_factory=CorsSettings)


@lru_cache
def get_settings() -> Settings:
    """Return the cached singleton settings instance."""
    return Settings()
