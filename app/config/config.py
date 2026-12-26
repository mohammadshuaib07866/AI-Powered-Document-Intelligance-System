"""Typed configuration with hosted model providers"""
 
import os
from dataclasses import dataclass, field, fields
from math import isfinite
from pathlib import Path
from functools import lru_cache
from dotenv import load_dotenv
 
# Load the environment variables. Variables already set in the shell take priority.
load_dotenv()
 
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
 
EMBEDDING_PROVIDERS = ("google", "huggingface", "openai", "local")
 
 
# Helper functions: a blank value counts as unset.
def _get_str(name: str, default: str = "") -> str:
    return os.getenv(name, "").strip() or default
 
 
def _get_int(name: str, default: int) -> int:
    raw = _get_str(name, str(default))
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None
 
 
def _get_float(name: str, default: float) -> float:
    raw = _get_str(name, str(default))
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None
 
 
@dataclass(frozen=True)
class Settings:
    """Typed application configuration and validation."""
    app_env: str = "development"
    auth_mode: str = "sqlite"
    jwt_secret: str = field(default="", repr=False)
    jwt_issuer: str = "enterprise-document-intelligence-system"
    jwt_audience: str = "edis-api"
    storage_dir: Path | None = None
    dataset_dir: Path = _PROJECT_ROOT / "documents"
    output_dir: Path = _PROJECT_ROOT / "output"
    llm_provider: str = "groq"
    chat_llm_provider: str | None = None
    embedding_provider: str = "huggingface"
    vector_backend: str = "chroma"
    google_api_key: str = field(default="", repr=False)
    groq_api_key: str = field(default="", repr=False)
    openai_api_key: str = field(default="", repr=False)
    huggingface_token: str = field(default="", repr=False)
    google_chat_model: str = "gemini-3.5-flash-lite"
    groq_chat_model: str = "qwen/qwen3.8-27b"
    openai_chat_model: str = "gpt-4.1-mini"
    groq_fallback_models: tuple[str, ...] = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")
    google_embedding_model: str = "models/gemini-embedding-001"
    openai_embedding_model: str = "text-embedding-3-small"
    huggingface_embedding_model: str = "BAAI/bge-small-en-v1.5"
    max_upload_mb: int = 15
    max_pages: int = 100
    max_extracted_chars: int = 500_000
    max_analysis_file_mb: int = 15
    max_analysis_pages: int = 150
    max_analysis_extracted_chars: int = 500_000
    requests_per_minute: int = 30
    requests_per_day: int = 100
    auth_attempts_per_minute: int = 10
    background_job_bytes: int = 16_000
    max_background_jobs_per_user: int = 2
    retrieval_min_similarity: float = 0.35
    retrieval_dense_candidates: int = 20
    retrieval_lexical_candidates: int = 20
    retrieval_context_size: int = 4
    retrieval_reranker: str = "local"
    retrieval_reranker_model: str = ""
    retrieval_reranker_min_score: float = 0.1
    cohere_api_key: str = field(default="", repr=False)
    model_temperature: float = 0.0
    model_timeout_seconds: int = 30
    model_max_retries: int = 1
    max_files_per_request: int = 5
    max_dataset_files: int = 100
    max_dataset_file_mb: int = 50
    max_dataset_pages: int = 1000
    max_dataset_extracted_chars: int = 5_000_000
    chunk_size: int = 1600
    chunk_overlap: int = 100
    cors_origins: tuple[str, ...] = ("http://localhost:8080", "http://127.0.0.1:8080")
 
    @property
    def storage_root(self) -> Path:
        """Returns the resolved root directory used for application storage."""
        return self.storage_dir if self.storage_dir is not None else self.output_dir / "storage"
 
    @property
    def chat_provider(self) -> str:
        """Returns the chat provider selected by the configuration."""
        return self.chat_llm_provider or self.llm_provider
 
    @classmethod
    def from_env(cls) -> "Settings":
        """Creates settings from environment variables and validates them."""
        # Every int and float field is read from the upper-case variable of the same name.
        numbers = {
            f.name: (_get_int if type(f.default) is int else _get_float)(f.name.upper(), f.default)
            for f in fields(cls)
            if type(f.default) in (int, float)
        }
        storage_dir = _get_str("STORAGE_DIR")
        cors_origins = _get_str("CORS_ORIGINS", ",".join(cls.cors_origins))
 
        return cls(
            app_env=_get_str("APP_ENV", cls.app_env).lower(),
            auth_mode=_get_str("AUTH_MODE", cls.auth_mode).lower(),
            jwt_secret=_get_str("JWT_SECRET"),
            jwt_issuer=_get_str("JWT_ISSUER", cls.jwt_issuer),
            jwt_audience=_get_str("JWT_AUDIENCE", cls.jwt_audience),
            storage_dir=Path(storage_dir).resolve() if storage_dir else cls.storage_dir,
            dataset_dir=Path(_get_str("DATASET_DIR", str(cls.dataset_dir))).resolve(),
            output_dir=Path(_get_str("OUTPUT_DIR", str(cls.output_dir))).resolve(),
            llm_provider=_get_str("LLM_PROVIDER", cls.llm_provider).lower(),
            chat_llm_provider=_get_str("CHAT_LLM_PROVIDER").lower() or None,
            embedding_provider=_get_str("EMBEDDING_PROVIDER", cls.embedding_provider).lower(),
            vector_backend=_get_str("VECTOR_BACKEND", cls.vector_backend).lower(),
            google_api_key=_get_str("GOOGLE_API_KEY"),
            groq_api_key=_get_str("GROQ_API_KEY"),
            openai_api_key=_get_str("OPENAI_API_KEY"),
            huggingface_token=_get_str("HF_TOKEN") or _get_str("HUGGINGFACEHUB_API_TOKEN"),
            google_chat_model=_get_str("GOOGLE_CHAT_MODEL", cls.google_chat_model),
            groq_chat_model=_get_str("GROQ_CHAT_MODEL", cls.groq_chat_model),
            openai_chat_model=_get_str("OPENAI_CHAT_MODEL", cls.openai_chat_model),
            google_embedding_model=_get_str("GOOGLE_EMBEDDING_MODEL", cls.google_embedding_model),
            openai_embedding_model=_get_str("OPENAI_EMBEDDING_MODEL", cls.openai_embedding_model),
            huggingface_embedding_model=_get_str(
                "HUGGINGFACE_EMBEDDING_MODEL", cls.huggingface_embedding_model
            ),
            retrieval_reranker=_get_str("RETRIEVAL_RERANKER", cls.retrieval_reranker).lower(),
            retrieval_reranker_model=_get_str("RETRIEVAL_RERANKER_MODEL"),
            cohere_api_key=_get_str("COHERE_API_KEY"),
            cors_origins=tuple(o.strip() for o in cors_origins.split(",") if o.strip()),
            **numbers,
        ).validate()
 
    def validate(self) -> "Settings":
        """Checks provider choices, credentials, and configured size and rate limits."""
        if self.app_env not in ("development", "test", "production"):
            raise ValueError("APP_ENV must be development, test or production")
        if self.auth_mode not in ("sqlite", "local", "jwt"):
            raise ValueError("AUTH_MODE must be sqlite, local or jwt")
        if self.app_env == "production" and self.auth_mode != "jwt":
            raise ValueError("Production requires AUTH_MODE=jwt")
        if self.auth_mode == "jwt" and len(self.jwt_secret) < 32:
            raise ValueError("JWT_SECRET must be at least 32 characters in jwt mode")
        if self.llm_provider not in ("google", "groq", "openai"):
            raise ValueError("LLM_PROVIDER must be google, groq or openai")
        if self.chat_provider not in ("google", "groq", "openai"):
            raise ValueError("CHAT_LLM_PROVIDER must be google, groq or openai")
        if self.embedding_provider not in EMBEDDING_PROVIDERS:
            raise ValueError("EMBEDDING_PROVIDER must be google, huggingface, openai or local")
        if self.vector_backend != "chroma":
            raise ValueError("VECTOR_BACKEND must be chroma")
        if "google" in (self.llm_provider, self.chat_provider, self.embedding_provider):
            if not self.google_api_key:
                raise ValueError("GOOGLE_API_KEY required for google models")
        if "groq" in (self.llm_provider, self.chat_provider) and not self.groq_api_key:
            raise ValueError("GROQ_API_KEY required for Groq model")
        if "openai" in (self.llm_provider, self.chat_provider, self.embedding_provider) \
                and not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY required for OpenAI models")
        if self.embedding_provider == "huggingface" and not self.huggingface_token:
            raise ValueError("HF_TOKEN or HUGGINGFACEHUB_API_TOKEN required for Hugging Face inference")
        limits = (
            self.max_upload_mb,
            self.max_pages,
            self.max_extracted_chars,
            self.max_analysis_file_mb,
            self.max_analysis_pages,
            self.max_analysis_extracted_chars,
            self.max_files_per_request,
            self.max_dataset_files,
            self.max_dataset_file_mb,
            self.max_dataset_pages,
            self.max_dataset_extracted_chars,
        )
        if any(value < 1 for value in limits):
            raise ValueError("Upload limits must be positive")
        if min(self.requests_per_minute, self.requests_per_day, self.auth_attempts_per_minute,
               self.background_job_bytes, self.max_background_jobs_per_user, self.model_timeout_seconds) < 1:
            raise ValueError("Rate, quota, background job and timeout limits must be positive")
        if not 0 <= self.retrieval_min_similarity <= 1 or not 0 <= self.retrieval_reranker_min_score <= 1:
            raise ValueError("Retrieval similarity and reranker score thresholds must be 0 to 1")
        if not all(1 <= count <= 100 for count in (self.retrieval_dense_candidates, self.retrieval_lexical_candidates)):
            raise ValueError("Dense and lexical candidate counts must be 1 to 100")
        if not 1 <= self.retrieval_context_size <= 12:
            raise ValueError("RETRIEVAL_CONTEXT_SIZE must be 1 to 12")
        if self.retrieval_reranker not in ("local", "cohere", "none"):
            raise ValueError("RETRIEVAL_RERANKER must be local, cohere or none")
        if self.retrieval_reranker == "cohere" and not self.cohere_api_key:
            raise ValueError("COHERE_API_KEY is required for the Cohere reranker")
        if not isfinite(self.model_temperature) or not 0 <= self.model_temperature <= 1 or not 0 <= self.model_max_retries <= 3:
            raise ValueError("Model temperature must be 0 to 1 and model retries 0 to 3")
        if not 1 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be >= 1 and < CHUNK_SIZE")
        if "*" in self.cors_origins:
            raise ValueError("Wildcard CORS is disabled; configure allowed origins explicitly")
        return self
 
 
@lru_cache
def get_settings() -> Settings:
    """Returns the cached application settings."""
    return Settings.from_env()
 