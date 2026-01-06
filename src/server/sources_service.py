import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from uuid import uuid4

import httpx

from .config import AppConfig
from .hash_registry import FsHashRegistry, HashRegistry, RedisHashRegistry
from .ingest_events import send_ingest_event
from .job_store import InMemoryJobStore, JobStore, RedisJobStore
from .metadata_ingestion import (
    build_metadata_hash_input,
    build_metadata_snapshot,
    compute_metadata_hash,
    load_ingest_config,
    normalize_ingest_config,
)
from .metadata_pipeline import persist_metadata
from .ingest_pipeline import run_ingest_pipeline
from .metadata_store import FsMetadataStore, MetadataStore, RedisMetadataStore
from .source_registry import FsSourceRegistry, RedisSourceRegistry, SourceRegistry
from .schemas import IngestRequest, IngestResponse, IngestSourceState, IngestStatusResponse
from .vector_store import delete_collection
from .ingest_common import _sha256_hex
from .pdf_ingestor import load_pdf_bytes, probe_pdf_effective_hash
from .web_ingestor import probe_web_effective_hash


JobStoreFactory = Callable[[AppConfig], JobStore]
JOB_STORE_FACTORIES: Dict[str, JobStoreFactory] = {
    "memory": lambda _cfg: InMemoryJobStore(),
    "redis": lambda cfg: RedisJobStore(url=cfg.redis_url) if cfg.redis_url else InMemoryJobStore(),
}

MetadataStoreFactory = Callable[[AppConfig], MetadataStore]
METADATA_STORE_FACTORIES: Dict[str, MetadataStoreFactory] = {
    "fs": lambda cfg: FsMetadataStore(cfg.metadata_root),
    "redis": lambda cfg: RedisMetadataStore(url=cfg.redis_url) if cfg.redis_url else FsMetadataStore(cfg.metadata_root),
}

HashRegistryFactory = Callable[[AppConfig], HashRegistry]
HASH_REGISTRY_FACTORIES: Dict[str, HashRegistryFactory] = {
    "fs": lambda cfg: FsHashRegistry(cfg.metadata_root),
    "redis": lambda cfg: RedisHashRegistry(url=cfg.redis_url) if cfg.redis_url else FsHashRegistry(cfg.metadata_root),
}

SourceRegistryFactory = Callable[[AppConfig], SourceRegistry]
SOURCE_REGISTRY_FACTORIES: Dict[str, SourceRegistryFactory] = {
    "fs": lambda cfg: FsSourceRegistry(cfg.metadata_root),
    "redis": lambda cfg: RedisSourceRegistry(url=cfg.redis_url) if cfg.redis_url else FsSourceRegistry(cfg.metadata_root),
}


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() not in ("false", "0", "no", "off", "none", "")
    try:
        return bool(int(value))
    except Exception:
        return default


def _normalize_verbosity(value: Any) -> str:
    val = str(value).lower().strip() if value is not None else "normal"
    if val not in ("quiet", "normal", "verbose"):
        return "normal"
    return val


def _infer_embedding_dim(features: Dict[str, Any]) -> int:
    """Derive embedding dimension from config; falls back to defaults."""
    embed_conf = features.get("embedding") or {}
    dim_value = embed_conf.get("dim")
    if dim_value is not None:
        try:
            return int(dim_value)
        except Exception:
            pass

    dense_model = str(embed_conf.get("dense_model") or "").lower()
    if "text-embedding-3-large" in dense_model:
        return 3072
    if "text-embedding-3-small" in dense_model:
        return 1536
    if "text-embedding-ada-002" in dense_model or "ada-002" in dense_model:
        return 1536
    return 256


class SourcesService:
    def __init__(self, cfg: AppConfig, metadata_store: MetadataStore | None = None, hash_registry: HashRegistry | None = None) -> None:
        self.cfg = cfg
        backend = os.getenv("JOB_STORE_BACKEND", cfg.job_store_backend).lower()
        factory = JOB_STORE_FACTORIES.get(backend, JOB_STORE_FACTORIES["memory"])
        self.store = factory(self.cfg)
        metadata_backend = os.getenv("METADATA_STORE", cfg.metadata_store_backend).lower()
        metadata_factory = METADATA_STORE_FACTORIES.get(metadata_backend, METADATA_STORE_FACTORIES["fs"])
        self.metadata_store = metadata_store or metadata_factory(self.cfg)
        hash_factory = HASH_REGISTRY_FACTORIES.get(metadata_backend, HASH_REGISTRY_FACTORIES["fs"])
        self.hash_registry = hash_registry or hash_factory(self.cfg)
        source_factory = SOURCE_REGISTRY_FACTORIES.get(metadata_backend, SOURCE_REGISTRY_FACTORIES["fs"])
        self.source_registry = source_factory(self.cfg)

    async def metadata_ingest(self, req: IngestRequest) -> IngestResponse:
        job_id = f"metadata-{uuid4().hex}"
        callback_url = req.callback_url or self.cfg.webhook_url
        verbosity = _normalize_verbosity(req.verbosity)
        now = datetime.now(timezone.utc)

        ingest_config, config_dir = load_ingest_config(self.cfg, req)
        normalized = normalize_ingest_config(ingest_config, config_dir)
        topic = normalized["topic"]
        corpus_id = normalized["corpus_id"]

        metadata_hash_input = build_metadata_hash_input(normalized)
        metadata_snapshot = build_metadata_snapshot(normalized)
        metadata_hash = compute_metadata_hash(metadata_hash_input)
        existing_hash = await self.hash_registry.read_hash(topic)

        if existing_hash == metadata_hash:
            message = f"metadata unchanged for topic: {topic}"
            status = IngestStatusResponse(
                job_id=job_id,
                status="succeeded",
                progress=1.0,
                errors=[],
                sources=[
                    IngestSourceState(
                        source_id="metadata",
                        status="succeeded",
                        progress=1.0,
                        message=message,
                        errors=[],
                        updated_at=now,
                    )
                ],
                corpus_id=corpus_id,
                source_ids=[],
                created_at=now,
                updated_at=now,
            )
            await self.store.create_job(status)
            async def _notify_noop() -> None:
                try:
                    async with httpx.AsyncClient(timeout=2.0) as client:
                        await send_ingest_event(
                            client,
                            callback_url,
                            job_id=job_id,
                            phase="metadata",
                            event_type="metadata.unchanged",
                            stage="terminated",
                            severity="info",
                            message=message,
                            source_id="metadata",
                            verbosity=verbosity,
                            details={"metadata_hash": metadata_hash},
                            accepted=False,
                        )
                except Exception:
                    return

            asyncio.create_task(_notify_noop())
            return IngestResponse(job_id=job_id, accepted=False, message=message)

        sources: List[IngestSourceState] = [
            IngestSourceState(
                source_id="metadata",
                status="accepted",
                progress=0.0,
                message="metadata accepted",
                errors=[],
                updated_at=now,
            )
        ]

        status = IngestStatusResponse(
            job_id=job_id,
            status="accepted",
            progress=0.0,
            errors=[],
            sources=sources,
            corpus_id=corpus_id,
            source_ids=[],
            created_at=now,
            updated_at=now,
        )
        await self.store.create_job(status)
        asyncio.create_task(
            self._process_metadata_ingest(
                job_id=job_id,
                callback_url=callback_url,
                metadata_hash=metadata_hash,
                metadata_payload=metadata_snapshot,
                topic=topic,
                existing_metadata_hash=existing_hash,
                corpus_id=corpus_id,
                verbosity=verbosity,
            )
        )
        return IngestResponse(job_id=job_id, message=f"metadata ingest accepted for topic: {topic}")

    async def sources_ingest(self, req: IngestRequest) -> IngestResponse:
        job_id = f"sources-{uuid4().hex}"
        callback_url = req.callback_url or self.cfg.webhook_url
        verbosity = _normalize_verbosity(req.verbosity)
        now = datetime.now(timezone.utc)

        ingest_config, config_dir = load_ingest_config(self.cfg, req)
        normalized = normalize_ingest_config(ingest_config, config_dir)
        topic = normalized["topic"]
        source_ids = normalized["source_ids"]
        request_metadata_hash = compute_metadata_hash(build_metadata_hash_input(normalized))

        # Load authoritative metadata snapshot and hash to validate sources ingest.
        try:
            stored_metadata = await self.metadata_store.read_metadata(topic)
        except Exception:
            stored_metadata = None
        if stored_metadata is None:
            message = f"metadata not ingested for topic: {topic}; call /api/metadata_ingest first"
            status = IngestStatusResponse(
                job_id=job_id,
                status="failed",
                progress=0.0,
                errors=[message],
                sources=[
                    IngestSourceState(
                        source_id="metadata",
                        status="failed",
                        progress=0.0,
                        message=message,
                        errors=[message],
                        updated_at=now,
                    )
                ],
                corpus_id=None,
                source_ids=source_ids,
                created_at=now,
                updated_at=now,
            )
            await self.store.create_job(status)
            async with httpx.AsyncClient(timeout=2.0) as client:
                await send_ingest_event(
                    client,
                    callback_url,
                    job_id=job_id,
                    phase="sources",
                    event_type="sources.metadata_missing",
                    stage="terminated",
                    severity="error",
                    message=message,
                    source_id="metadata",
                    verbosity=verbosity,
                    accepted=False,
                )
            return IngestResponse(job_id=job_id, accepted=False, message=message)

        existing_hash = await self.hash_registry.read_hash(topic)
        meta_section = stored_metadata.get("metadata") if isinstance(stored_metadata, dict) else None
        meta_section = meta_section or {}
        stored_hash_input = {"metadata": meta_section}
        stored_metadata_hash = compute_metadata_hash(stored_hash_input)
        if existing_hash is None or existing_hash != stored_metadata_hash:
            message = f"metadata hash mismatch for topic: {topic}; re-run /api/metadata_ingest with the latest metadata"
            status = IngestStatusResponse(
                job_id=job_id,
                status="failed",
                progress=0.0,
                errors=[message],
                sources=[
                    IngestSourceState(
                        source_id="metadata",
                        status="failed",
                        progress=0.0,
                        message=message,
                        errors=[message],
                        updated_at=now,
                    )
                ],
                corpus_id=None,
                source_ids=source_ids,
                created_at=now,
                updated_at=now,
            )
            await self.store.create_job(status)
            async with httpx.AsyncClient(timeout=2.0) as client:
                await send_ingest_event(
                    client,
                    callback_url,
                    job_id=job_id,
                    phase="sources",
                    event_type="sources.metadata_hash_mismatch",
                    stage="terminated",
                    severity="error",
                    message=message,
                    source_id="metadata",
                    verbosity=verbosity,
                    details={"expected_hash": stored_metadata_hash, "provided_hash": existing_hash},
                    accepted=False,
                )
            return IngestResponse(job_id=job_id, accepted=False, message=message)

        if request_metadata_hash != stored_metadata_hash:
            message = (
                f"provided metadata differs from stored metadata for topic: {topic}; "
                "re-run /api/metadata_ingest with this config before sources_ingest"
            )
            status = IngestStatusResponse(
                job_id=job_id,
                status="failed",
                progress=0.0,
                errors=[message],
                sources=[
                    IngestSourceState(
                        source_id="metadata",
                        status="failed",
                        progress=0.0,
                        message=message,
                        errors=[message],
                        updated_at=now,
                    )
                ],
                corpus_id=None,
                source_ids=source_ids,
                created_at=now,
                updated_at=now,
            )
            await self.store.create_job(status)
            async with httpx.AsyncClient(timeout=2.0) as client:
                await send_ingest_event(
                    client,
                    callback_url,
                    job_id=job_id,
                    phase="sources",
                    event_type="sources.metadata_config_mismatch",
                    stage="terminated",
                    severity="error",
                    message=message,
                    source_id="metadata",
                    verbosity=verbosity,
                    details={"provided_hash": request_metadata_hash, "stored_hash": stored_metadata_hash},
                    accepted=False,
                )
            return IngestResponse(job_id=job_id, accepted=False, message=message)

        # Force normalized values to the stored metadata snapshot to avoid drift.
        normalized["corpus"] = meta_section.get("corpus") or normalized.get("corpus")
        normalized["features"] = meta_section.get("features") or normalized.get("features")
        normalized["job"] = meta_section.get("job") or normalized.get("job")
        normalized["version"] = meta_section.get("version") or normalized.get("version")
        normalized["topic"] = (meta_section.get("corpus") or {}).get("main_topic") or normalized.get("topic")
        normalized["corpus_id"] = (meta_section.get("corpus") or {}).get("collection_name") or normalized.get("corpus_id")
        corpus_id = normalized["corpus_id"]
        metadata_hash = stored_metadata_hash
        metadata_payload = stored_metadata
        prev_source_hashes = await self.source_registry.read_source_hashes(topic)

        # Fast-path: if metadata unchanged and all sources unchanged, short-circuit without ingest.
        if existing_hash == stored_metadata_hash and prev_source_hashes:
            unchanged = await self._all_sources_unchanged(
                normalized=normalized,
                prev_source_hashes=prev_source_hashes,
                config_dir=config_dir,
                callback_url=callback_url,
                job_id=job_id,
            )
            if unchanged:
                now = datetime.now(timezone.utc)
                sources_state: List[IngestSourceState] = []
                for sid in source_ids:
                    sources_state.append(
                        IngestSourceState(
                            source_id=sid,
                            status="succeeded",
                            progress=1.0,
                            message="source unchanged; skipped ingestion",
                            errors=[],
                            updated_at=now,
                        )
                    )
                status = IngestStatusResponse(
                    job_id=job_id,
                    status="succeeded",
                    progress=1.0,
                    errors=[],
                    sources=sources_state,
                    corpus_id=corpus_id,
                    source_ids=source_ids,
                    created_at=now,
                    updated_at=now,
                )
                await self.store.create_job(status)
                async with httpx.AsyncClient(timeout=2.0) as client:
                    await send_ingest_event(
                        client,
                        callback_url,
                        job_id=job_id,
                        phase="sources",
                        event_type="sources.skipped",
                        stage="completed",
                        severity="info",
                        message="sources unchanged; nothing ingested",
                        source_id=None,
                        verbosity=verbosity,
                        accepted=False,
                    )
                return IngestResponse(job_id=job_id, accepted=False, message="sources unchanged; nothing ingested")

        sources: List[IngestSourceState] = []
        for src_id in source_ids:
            sources.append(
                IngestSourceState(
                    source_id=src_id,
                    status="accepted",
                    progress=0.0,
                    message="source accepted",
                    errors=[],
                    updated_at=now,
                )
            )

        status = IngestStatusResponse(
            job_id=job_id,
            status="accepted",
            progress=0.0,
            errors=[],
            sources=sources,
            corpus_id=corpus_id,
            source_ids=source_ids,
            created_at=now,
            updated_at=now,
        )
        await self.store.create_job(status)
        asyncio.create_task(
            self._process_sources_ingest(
                job_id=job_id,
                callback_url=callback_url,
                normalized=normalized,
                metadata_hash=metadata_hash,
                metadata_payload=metadata_payload,
                existing_metadata_hash=existing_hash,
                verbosity=verbosity,
            )
                )
        return IngestResponse(job_id=job_id, message=f"sources ingest accepted for topic: {topic}")

    async def get_status(self, job_id: str) -> IngestStatusResponse:
        job = await self.store.get_job(job_id)
        if not job:
            raise KeyError(f"job_id not found: {job_id}")
        return job

    async def _process_metadata_ingest(
        self,
        *,
        job_id: str,
        callback_url: str,
        metadata_hash: str,
        metadata_payload: dict[str, Any],
        topic: str,
        existing_metadata_hash: Optional[str],
        corpus_id: str,
        verbosity: str,
    ) -> None:
        async with httpx.AsyncClient(timeout=60.0) as client:
            try:
                metadata_changed = existing_metadata_hash is not None and existing_metadata_hash != metadata_hash
                await persist_metadata(
                    topic=topic,
                    job_id=job_id,
                    metadata_payload=metadata_payload,
                    metadata_hash=metadata_hash,
                    metadata_store=self.metadata_store,
                    hash_registry=self.hash_registry,
                    store=self.store,
                    client=client,
                    callback_url=callback_url,
                    metadata_weight=1.0,
                    verbosity=verbosity,
                )
                if metadata_changed:
                    try:
                        await self.source_registry.reset_topic(topic)
                    except Exception:
                        pass
                    try:
                        collection = f"{self.cfg.qdrant_collection_prefix}-{corpus_id}" if self.cfg.qdrant_collection_prefix else corpus_id
                        await delete_collection(client, self.cfg.qdrant_url, collection)
                    except Exception:
                        pass
                job = await self.store.get_job(job_id)
                if job:
                    job.status = "succeeded"
                    job.progress = 1.0
                    job.updated_at = datetime.now(timezone.utc)
                    if job.sources:
                        job.sources[0].status = "succeeded"
                        job.sources[0].message = "metadata persisted"
                        job.sources[0].progress = 1.0
                        job.sources[0].updated_at = job.updated_at
                    await self.store.update_job(job)
                await send_ingest_event(
                    client,
                    callback_url,
                    job_id=job_id,
                    phase="metadata",
                    event_type="metadata.completed",
                    stage="completed",
                    severity="info",
                    message="metadata ingest completed",
                    source_id="metadata",
                    verbosity=verbosity,
                    details={"metadata_hash": metadata_hash},
                )
            except Exception as exc:  # pragma: no cover - best effort logging pathway
                job = await self.store.get_job(job_id)
                if job:
                    job.status = "failed"
                    job.errors.append(str(exc))
                    job.updated_at = datetime.now(timezone.utc)
                    for js in job.sources:
                        js.status = "failed"
                        js.message = str(exc)
                        js.updated_at = job.updated_at
                    await self.store.update_job(job)
                await send_ingest_event(
                    client,
                    callback_url,
                    job_id=job_id,
                    phase="metadata",
                    event_type="metadata.failed",
                    stage="failed",
                    severity="error",
                    message=str(exc),
                    source_id="metadata",
                    verbosity=verbosity,
                    accepted=False,
                )

    async def _process_sources_ingest(
        self,
        *,
        job_id: str,
        callback_url: str,
        normalized: dict[str, Any],
        metadata_hash: str,
        metadata_payload: dict[str, Any],
        existing_metadata_hash: Optional[str],
        verbosity: str,
    ) -> None:
        async with httpx.AsyncClient(timeout=60.0) as client:
            try:
                await run_ingest_pipeline(
                    job_id=job_id,
                    callback_url=callback_url,
                    normalized=normalized,
                    metadata_hash=metadata_hash,
                    metadata_payload=metadata_payload,
                    metadata_store=self.metadata_store,
                    hash_registry=self.hash_registry,
                    source_registry=self.source_registry,
                    store=self.store,
                    client=client,
                    cfg=self.cfg,
                    existing_metadata_hash=existing_metadata_hash,
                    process_metadata=False,
                    metadata_only_change=False,
                    metadata_weight=0.0,
                    sources_weight=1.0,
                    verbosity=verbosity,
                )
            except Exception as exc:  # pragma: no cover - best effort logging pathway
                job = await self.store.get_job(job_id)
                if job:
                    job.status = "failed"
                    job.errors.append(str(exc))
                    job.updated_at = datetime.now(timezone.utc)
                    for js in job.sources:
                        js.status = "failed"
                        js.message = str(exc)
                        js.updated_at = job.updated_at
                    await self.store.update_job(job)
                await send_ingest_event(
                    client,
                    callback_url,
                    job_id=job_id,
                    phase="sources",
                    event_type="sources.failed",
                    stage="failed",
                    severity="error",
                    message=str(exc),
                    source_id=None,
                    verbosity=verbosity,
                    accepted=False,
                    details={"error": str(exc)},
                )

    async def _all_sources_unchanged(
        self,
        *,
        normalized: dict[str, Any],
        prev_source_hashes: dict[str, str],
        config_dir: Path | None,
        callback_url: str,
        job_id: str,
    ) -> bool:
        """Return True if all sources hash to the same value as registry."""
        pdfs_root = Path(os.getenv("PDFS_HOST_PATH", self.cfg.metadata_root))
        source_defs: List[dict[str, Any]] = normalized.get("sources") or []
        if not source_defs:
            return False
        features: Dict[str, Any] = normalized.get("features") or {}
        chunk_conf = features.get("chunking") or {}
        chunk_tokens = int(chunk_conf.get("max_tokens") or 800)
        chunk_overlap = int(chunk_conf.get("overlap_tokens") or 200)
        embed_conf = features.get("embedding") or {}
        dense_model = embed_conf.get("dense_model") or self.cfg.embedding_model or "stub"
        effective_features = dict(features)
        effective_embed_conf = dict(embed_conf)
        effective_embed_conf.setdefault("dense_model", dense_model)
        effective_features["embedding"] = effective_embed_conf
        embed_dim = _infer_embedding_dim(effective_features)
        enable_sparse = _as_bool(embed_conf.get("enable_sparse"), self.cfg.enable_sparse)
        sparse_model = embed_conf.get("sparse_model") or self.cfg.sparse_model
        sparse_provider = embed_conf.get("sparse_provider") or self.cfg.sparse_provider
        labeler_conf = features.get("metadata_labeler") or {}
        enable_labeler = _as_bool(labeler_conf.get("enabled"), self.cfg.enable_metadata_labeler)
        labeler_model = labeler_conf.get("model") or self.cfg.labeler_model
        config_fingerprint = _sha256_hex(
            json.dumps(
                {
                    "chunk_tokens": chunk_tokens,
                    "chunk_overlap": chunk_overlap,
                    "embed_dim": embed_dim,
                    "dense_model": dense_model,
                    "enable_sparse": enable_sparse,
                    "sparse_model": sparse_model,
                    "sparse_provider": sparse_provider,
                    "enable_labeler": enable_labeler,
                    "labeler_model": labeler_model,
                },
                sort_keys=True,
            )
        )
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                for idx, source in enumerate(source_defs):
                    src_id = source.get("id") or f"source-{idx}"
                    prev_hash = prev_source_hashes.get(src_id)
                    if not prev_hash:
                        return False
                    per_doc_type = (
                        str(source.get("doc_type") or (normalized.get("corpus") or {}).get("source_type") or "")
                        .lower()
                        .strip()
                    )
                    if not per_doc_type:
                        return False
                    if per_doc_type == "repo":
                        return False
                    if per_doc_type == "pdf":
                        effective_hash = await probe_pdf_effective_hash(
                            source=source,
                            metadata_root=self.cfg.metadata_root,
                            pdfs_root=pdfs_root,
                            config_dir=config_dir,
                            config_fingerprint=config_fingerprint,
                            client=client,
                            doc_type=per_doc_type,
                        )
                    elif per_doc_type == "website":
                        effective_hash = await probe_web_effective_hash(
                            source=source,
                            config_fingerprint=config_fingerprint,
                            client=client,
                            doc_type=per_doc_type,
                        )
                    else:
                        return False
                    if effective_hash is None or effective_hash != prev_hash:
                        return False
            return True
        except Exception:
            return False
