import os
from pathlib import Path
from typing import Any, Optional

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


def load_config() -> dict[str, Any]:
    """Load config.yml if present; fall back to empty dict when missing/unreadable."""
    config_path = Path(__file__).resolve().parent / "config.yml"
    if not config_path.exists() or yaml is None:
        return {}
    try:
        with config_path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}


class AppConfig:
    """Centralized configuration and paths for the server."""

    def __init__(self, config: Optional[dict[str, Any]] = None) -> None:
        self.config = config or load_config()
        self.webhook_url = os.getenv("WEBHOOK_URL", "http://localhost:8100/webhook")
        self.redis_url = os.getenv("REDIS_URL")
        self.job_store_backend = os.getenv("JOB_STORE_BACKEND", "memory")  # memory | redis
        self.metadata_store_backend = os.getenv("METADATA_STORE", "fs")  # fs | redis
        self.qdrant_host = os.getenv("QDRANT_HOST", "localhost")
        self.qdrant_port = int(os.getenv("QDRANT_PORT", "6333"))
        self.qdrant_url = os.getenv("QDRANT_URL", f"http://{self.qdrant_host}:{self.qdrant_port}")
        self.qdrant_collection_prefix = os.getenv("QDRANT_COLLECTION_PREFIX", "").strip()
        # Qdrant index tuning (env defaults, manifest overrides apply later in ingest config).
        self.qdrant_hnsw_m = int(os.getenv("QDRANT_HNSW_M", "0") or 0) or None
        self.qdrant_hnsw_ef_construct = int(os.getenv("QDRANT_HNSW_EF_CONSTRUCT", "0") or 0) or None
        self.qdrant_sparse_index_on_disk = os.getenv("QDRANT_SPARSE_INDEX_ON_DISK", "true").lower() not in (
            "false",
            "0",
            "no",
        )
        self.qdrant_default_segment_number = int(os.getenv("QDRANT_DEFAULT_SEGMENT_NUMBER", "0") or 0) or None
        default_root = Path(__file__).resolve().parent.parent.parent / "artifacts/uploads"
        self.metadata_root = Path(os.getenv("METADATA_ROOT", default_root)).resolve()
        self.metadata_root.mkdir(parents=True, exist_ok=True)
        try:
            self.source_ingest_concurrency = max(1, int(os.getenv("SOURCE_INGEST_CONCURRENCY", "4")))
        except Exception:
            self.source_ingest_concurrency = 4
        try:
            self.source_ingest_max_retries = max(1, int(os.getenv("SOURCE_INGEST_MAX_RETRIES", "3")))
        except Exception:
            self.source_ingest_max_retries = 3
        # Hybrid vectorization and labeler toggles.
        self.enable_sparse = os.getenv("ENABLE_SPARSE", "true").lower() not in ("false", "0", "no")
        self.sparse_provider = os.getenv("SPARSE_PROVIDER", "fastembed")
        self.sparse_model = os.getenv("SPARSE_MODEL", "BAAI/bge-small-en-v1.5")
        self.enable_metadata_labeler = os.getenv("ENABLE_METADATA_LABELER", "true").lower() not in ("false", "0", "no")
        self.labeler_model = os.getenv("METADATA_LABELER_MODEL", "stub")
        self.labeler_api_key = os.getenv("METADATA_LABELER_API_KEY")
        # Dense embedding provider (OpenAI) toggled by manifest dense_model; defaults to stub for offline/dev.
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "stub")
        self.embedding_api_key = os.getenv("EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.embedding_base_url = os.getenv("EMBEDDING_BASE_URL") or os.getenv(
            "OPENAI_BASE_URL", "https://api.openai.com/v1/embeddings"
        )
