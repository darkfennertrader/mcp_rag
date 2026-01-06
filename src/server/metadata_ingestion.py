import hashlib
import json
from pathlib import Path
from typing import Any

from .config import AppConfig
from .schemas import IngestRequest

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


def load_ingest_config(cfg: AppConfig, req: IngestRequest) -> tuple[dict[str, Any], Path | None]:
    """Load ingestion config from inline payload, path, or legacy metadata field.

    Returns a tuple of (config, config_dir) where config_dir is the directory of
    the config file when loaded from disk (used for resolving relative source files).
    """
    if req.config:
        return req.config, None
    if req.config_path:
        path = Path(req.config_path)
        if not path.is_absolute():
            path = (cfg.metadata_root / req.config_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"config_path not found: {path}")
        if yaml is None:
            raise ImportError("PyYAML is required to read config_path")
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return data, path.parent
    if req.metadata:
        return req.metadata, None
    raise ValueError("No ingestion config provided (expected config or config_path)")


def normalize_ingest_config(config: dict[str, Any], config_dir: Path | None = None) -> dict[str, Any]:
    """Extract metadata/sources (top-level only) and compute identifiers + normalized payload."""
    metadata_section = config.get("metadata")
    sources = config.get("sources")
    if not metadata_section:
        raise ValueError("ingestion config missing required 'metadata' section")
    if not sources:
        raise ValueError("ingestion config missing required 'sources' section")

    corpus = metadata_section.get("corpus") or {}
    job = metadata_section.get("job") or {}
    features = metadata_section.get("features") or {}
    query_phase = config.get("query_phase") or {}

    topic = corpus.get("main_topic") or corpus.get("topic") or "default"
    corpus_id = corpus.get("collection_name") or f"{topic}_default"
    source_ids = [s.get("id") for s in sources if s.get("id")]

    normalized = {
        "version": config.get("version"),
        "job": job,
        "corpus": corpus,
        "features": features,
        "sources": sources,
        "query_phase": query_phase,
        "topic": topic,
        "corpus_id": corpus_id,
        "source_ids": source_ids,
        "config_dir": str(config_dir) if config_dir else None,
    }
    return normalized


def persist_metadata(normalized: dict[str, Any], metadata_root: Path) -> dict[str, Any]:
    """(Deprecated) Kept for backward compatibility; delegates to fs write."""
    topic = normalized["topic"]
    topic_dir = metadata_root / "topics" / topic
    topic_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = topic_dir / "metadata.json"
    hash_path = topic_dir / "metadata.hash"

    snapshot = build_metadata_snapshot(normalized)
    hash_input = build_metadata_hash_input(normalized)
    hash_str = compute_metadata_hash(hash_input)

    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2)
    with hash_path.open("w", encoding="utf-8") as f:
        f.write(hash_str)

    return {
        "hash": hash_str,
        "metadata_path": metadata_path,
        "hash_path": hash_path,
    }


def build_metadata_hash_input(normalized: dict[str, Any]) -> dict[str, Any]:
    """Isolate metadata-only fields for change detection."""
    metadata_section = {
        "version": normalized.get("version"),
        "job": normalized.get("job"),
        "corpus": normalized.get("corpus"),
        "features": normalized.get("features"),
    }
    return {"metadata": metadata_section}


def build_metadata_snapshot(normalized: dict[str, Any]) -> dict[str, Any]:
    """Full snapshot to persist (metadata + sources) without affecting the hash."""
    return {
        "metadata": {
            "version": normalized.get("version"),
            "job": normalized.get("job"),
            "corpus": normalized.get("corpus"),
            "features": normalized.get("features"),
        },
        "sources": normalized.get("sources"),
        "query_phase": normalized.get("query_phase"),
    }


def compute_metadata_hash(data: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
