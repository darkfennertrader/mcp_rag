import asyncio
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import httpx

from .config import AppConfig
from .hash_registry import HashRegistry
from .ingest_events import send_ingest_event
from .job_store import JobStore
from .metadata_pipeline import persist_metadata
from .metadata_store import MetadataStore
from .ingest_common import _sha256_hex, update_job_source
from .pdf_ingestor import process_pdf_source
from .web_ingestor import process_web_source
from .source_registry import SourceRegistry
from .vector_store import (
    delete_collection,
    delete_points_by_source,
    ensure_collection,
)


def _collection_name(prefix: str, corpus_id: str) -> str:
    if prefix:
        return f"{prefix}-{corpus_id}"
    return corpus_id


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
    # Basic mapping for common OpenAI models; default otherwise.
    if "text-embedding-3-large" in dense_model:
        return 3072
    if "text-embedding-3-small" in dense_model:
        return 1536
    if "text-embedding-ada-002" in dense_model or "ada-002" in dense_model:
        return 1536
    return 256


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


def _as_int(value: Any) -> int | None:
    try:
        if value is None:
            return None
        return int(value)
    except Exception:
        return None


async def run_ingest_pipeline(
    *,
    job_id: str,
    callback_url: str,
    normalized: dict[str, Any],
    metadata_hash: str,
    metadata_payload: dict[str, Any],
    metadata_store: MetadataStore,
    hash_registry: HashRegistry,
    source_registry: SourceRegistry,
    store: JobStore,
    client: httpx.AsyncClient,
    cfg: AppConfig,
    existing_metadata_hash: Optional[str],
    process_metadata: bool = True,
    metadata_only_change: bool = False,
    metadata_weight: float = 0.2,
    sources_weight: float = 0.8,
    verbosity: str = "normal",
) -> None:
    topic = normalized["topic"]
    corpus_id = normalized["corpus_id"]
    source_defs: Sequence[dict[str, Any]] = normalized.get("sources") or []
    source_ids = normalized.get("source_ids") or []
    total_sources = max(len(source_defs), 1)
    per_source_progress = sources_weight / total_sources
    features: Dict[str, Any] = normalized.get("features") or {}
    chunk_conf = features.get("chunking") or {}
    chunk_tokens = int(chunk_conf.get("max_tokens") or 800)
    chunk_overlap = int(chunk_conf.get("overlap_tokens") or 200)
    embed_conf = features.get("embedding") or {}
    dense_model = embed_conf.get("dense_model") or cfg.embedding_model or "stub"
    # Ensure embed_dim accounts for dense_model even when only provided via env.
    effective_features = dict(features)
    effective_embed_conf = dict(embed_conf)
    effective_embed_conf.setdefault("dense_model", dense_model)
    effective_features["embedding"] = effective_embed_conf
    embed_dim = _infer_embedding_dim(effective_features)
    enable_sparse = _as_bool(embed_conf.get("enable_sparse"), cfg.enable_sparse)
    sparse_model = embed_conf.get("sparse_model") or cfg.sparse_model
    sparse_provider = embed_conf.get("sparse_provider") or cfg.sparse_provider
    index_conf = features.get("index") or {}
    hnsw_conf = index_conf.get("hnsw") or {}
    hnsw_m = _as_int(hnsw_conf.get("m")) or cfg.qdrant_hnsw_m
    hnsw_ef_construct = _as_int(hnsw_conf.get("ef_construct")) or cfg.qdrant_hnsw_ef_construct
    sparse_index_on_disk = _as_bool(index_conf.get("sparse_on_disk"), cfg.qdrant_sparse_index_on_disk)
    optimizer_conf = index_conf.get("optimizers") or {}
    segment_number = _as_int(optimizer_conf.get("default_segment_number")) or cfg.qdrant_default_segment_number
    embedding_api_key = embed_conf.get("api_key") or cfg.embedding_api_key
    embedding_base_url = embed_conf.get("base_url") or cfg.embedding_base_url
    labeler_conf = features.get("metadata_labeler") or {}
    enable_labeler = _as_bool(
        labeler_conf.get("enabled"), cfg.enable_metadata_labeler
    )
    labeler_model = labeler_conf.get("model") or cfg.labeler_model
    labeler_api_key = cfg.labeler_api_key
    taxonomies = features.get("taxonomies") or {}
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
    config_dir = (
        Path(normalized["config_dir"]) if normalized.get("config_dir") else None
    )
    pdfs_root = Path(os.getenv("PDFS_HOST_PATH", cfg.metadata_root))
    shard_count = int((normalized.get("corpus") or {}).get("shard_number") or 1)
    max_concurrency = max(1, cfg.source_ingest_concurrency)
    concurrency = max(1, min(shard_count, max_concurrency))
    max_retries = max(1, cfg.source_ingest_max_retries)
    semaphore = asyncio.Semaphore(concurrency)
    hash_write_lock = asyncio.Lock()

    if process_metadata:
        await persist_metadata(
            topic=topic,
            job_id=job_id,
            metadata_payload=metadata_payload,
            metadata_hash=metadata_hash,
            metadata_store=metadata_store,
            hash_registry=hash_registry,
            store=store,
            client=client,
            callback_url=callback_url,
            metadata_weight=metadata_weight,
            verbosity=verbosity,
        )

    # Treat first-time ingest as "no change" for cleanup purposes; only drop collections when a prior hash exists and differs.
    metadata_changed = (
        existing_metadata_hash is not None
        and existing_metadata_hash != metadata_hash
    )
    collection = _collection_name(cfg.qdrant_collection_prefix, corpus_id)
    corpus_conf = normalized.get("corpus") or {}
    allowed_doc_types = {"pdf", "website", "repo"}
    corpus_doc_type = str(corpus_conf.get("source_type") or "").lower().strip()
    if corpus_doc_type and corpus_doc_type not in allowed_doc_types:
        raise ValueError(
            f"metadata.corpus.source_type must be one of {sorted(allowed_doc_types)}, got '{corpus_doc_type or 'missing'}'"
        )
    prev_source_hashes = await source_registry.read_source_hashes(topic)
    removed_sources = set(prev_source_hashes.keys()) - set(source_ids)

    # If only metadata changed and caller flagged source reuse, skip source reingest entirely.
    if metadata_only_change:
        # Mark job and sources as succeeded without touching Qdrant.
        job = await store.get_job(job_id)
        now = datetime.now(timezone.utc)
        if job:
            job.status = "succeeded"
            job.progress = 1.0
            job.updated_at = now
            for idx, src in enumerate(source_defs):
                src_id = src.get("id") or f"source-{idx}"
                for js in job.sources:
                    if js.source_id == src_id:
                        js.status = "succeeded"
                        js.message = "metadata changed; source skipped (no content change)"
                        js.progress = 1.0
                        js.updated_at = now
                        break
            await store.update_job(job)

        await send_ingest_event(
            client,
            callback_url,
            job_id=job_id,
            phase="sources",
            event_type="sources.skipped_metadata_only_change",
            stage="completed",
            severity="info",
            message="metadata updated; sources skipped (no content change)",
            source_id=None,
            verbosity=verbosity,
            details={"metadata_hash": metadata_hash},
        )
        await send_ingest_event(
            client,
            callback_url,
            job_id=job_id,
            phase="sources",
            event_type="sources.skipped_no_content_change",
            stage="completed",
            severity="info",
            message="sources skipped (no content change)",
            source_id="sources",
            verbosity=verbosity,
            accepted=False,
        )
        return

    if metadata_changed:
        await source_registry.reset_topic(topic)
        await send_ingest_event(
            client,
            callback_url,
            job_id=job_id,
            phase="sources",
            event_type="sources.metadata_changed_drop_collection",
            stage="processing",
            severity="info",
            message="metadata changed, dropping collection",
            source_id=None,
            verbosity=verbosity,
        )
        try:
            await delete_collection(client, cfg.qdrant_url, collection)
        except Exception:
            pass
    elif removed_sources:
        for removed in removed_sources:
            try:
                await send_ingest_event(
                    client,
                    callback_url,
                    job_id=job_id,
                    phase="sources",
                    event_type="sources.removing_stale",
                    stage="processing",
                    severity="info",
                    message="removing stale source before ingest",
                    source_id=removed,
                    verbosity=verbosity,
                )
                await delete_points_by_source(
                    client, cfg.qdrant_url, collection, removed
                )
                await source_registry.delete_source(topic, removed)
                await send_ingest_event(
                    client,
                    callback_url,
                    job_id=job_id,
                    phase="sources",
                    event_type="sources.removed_from_qdrant",
                    stage="completed",
                    severity="info",
                    message="removed source deleted from qdrant",
                    source_id=removed,
                    verbosity=verbosity,
                    accepted=False,
                )
            except Exception:
                await send_ingest_event(
                    client,
                    callback_url,
                    job_id=job_id,
                    phase="sources",
                    event_type="sources.remove_stale_failed",
                    stage="failed",
                    severity="error",
                    message="failed to delete stale source; proceeding",
                    source_id=removed,
                    verbosity=verbosity,
                    accepted=False,
                )
                continue

    # Ensure the collection exists once before parallel upserts to avoid racey creates.
    try:
        await ensure_collection(
            client,
            cfg.qdrant_url,
            collection,
            embed_dim,
            enable_sparse=enable_sparse,
            shard_number=shard_count,
            sparse_on_disk=sparse_index_on_disk,
            hnsw_m=hnsw_m,
            hnsw_ef_construct=hnsw_ef_construct,
            segment_number=segment_number,
        )
    except Exception:
        pass

    tasks = []
    for idx, source in enumerate(source_defs):
        src_id = source.get("id") or f"source-{idx}"
        prev_hash = None if metadata_changed else prev_source_hashes.get(src_id)
        tasks.append(
            asyncio.create_task(
                _process_source_with_retry(
                    source=source,
                    src_id=src_id,
                    idx=idx,
                    prev_hash=prev_hash,
                    max_retries=max_retries,
                    semaphore=semaphore,
                    hash_write_lock=hash_write_lock,
                    client=client,
                    callback_url=callback_url,
                    job_id=job_id,
                    collection=collection,
                    metadata_root=cfg.metadata_root,
                    pdfs_root=pdfs_root,
                    config_dir=config_dir,
                    per_source_progress=per_source_progress,
                    metadata_weight=metadata_weight,
                    embed_dim=embed_dim,
                    dense_model=dense_model,
                    chunk_tokens=chunk_tokens,
                    chunk_overlap=chunk_overlap,
                    source_registry=source_registry,
                    topic=topic,
                    corpus_id=corpus_id,
                    shard_count=shard_count,
                    store=store,
                    qdrant_url=cfg.qdrant_url,
                    allowed_doc_types=allowed_doc_types,
                    enable_sparse=enable_sparse,
                    sparse_model=sparse_model,
                    sparse_provider=sparse_provider,
                    sparse_index_on_disk=sparse_index_on_disk,
                    hnsw_m=hnsw_m,
                    hnsw_ef_construct=hnsw_ef_construct,
                    segment_number=segment_number,
                    enable_labeler=enable_labeler,
                    labeler_model=labeler_model,
                    labeler_api_key=labeler_api_key,
                    labeler_conf=labeler_conf,
                    taxonomies=taxonomies,
                    config_fingerprint=config_fingerprint,
                    embedding_api_key=embedding_api_key,
                    embedding_base_url=embedding_base_url,
                    verbosity=verbosity,
                )
            )
        )

    results = await asyncio.gather(*tasks) if tasks else []
    failed = [r for r in results if not r["success"]]
    ingested_any = any(r["ingested"] for r in results)
    now = datetime.now(timezone.utc)
    job = await store.get_job(job_id)
    if job:
        job.updated_at = now
        job.progress = 1.0
        if failed:
            job.status = "failed"
            for res in failed:
                if res.get("error"):
                    job.errors.append(res["error"])
        else:
            job.status = "succeeded"
        await store.update_job(job)
    final_status = "failed" if failed else "completed"
    final_msg = "pdf ingestion completed"
    final_accepted = True
    if failed:
        failed_ids = [res["source_id"] for res in failed]
        final_msg = f"completed with failures: {', '.join(failed_ids)}"
        final_accepted = False
    elif not ingested_any:
        final_msg = "sources unchanged; nothing ingested"
        final_accepted = False
    await send_ingest_event(
        client,
        callback_url,
        job_id=job_id,
        phase="sources",
        event_type="sources.completed",
        stage=final_status,
        severity="error" if failed else "info",
        message=final_msg,
        verbosity=verbosity,
        accepted=final_accepted,
        details=(
            {"failed_sources": [res["source_id"] for res in failed]}
            if failed
            else {}
        ),
    )


async def _process_source_with_retry(
    *,
    source: dict[str, Any],
    src_id: str,
    idx: int,
    prev_hash: Optional[str],
    max_retries: int,
    semaphore: asyncio.Semaphore,
    hash_write_lock: asyncio.Lock,
    client: httpx.AsyncClient,
    callback_url: str,
    job_id: str,
    collection: str,
    metadata_root: Path,
    pdfs_root: Path,
    config_dir: Path | None,
    per_source_progress: float,
    metadata_weight: float,
    embed_dim: int,
    dense_model: str,
    chunk_tokens: int,
    chunk_overlap: int,
    source_registry: SourceRegistry,
    topic: str,
    corpus_id: str,
    shard_count: int,
    store: JobStore,
    qdrant_url: str,
    allowed_doc_types: set[str],
    enable_sparse: bool,
    sparse_model: str,
    sparse_provider: str,
    sparse_index_on_disk: bool,
    hnsw_m: int | None,
    hnsw_ef_construct: int | None,
    segment_number: int | None,
    enable_labeler: bool,
    labeler_model: str,
    labeler_api_key: str | None,
    labeler_conf: dict[str, Any],
    taxonomies: dict[str, Any],
    config_fingerprint: str,
    embedding_api_key: str | None,
    embedding_base_url: str | None,
    verbosity: str,
) -> dict[str, Any]:
    last_exc: Exception | None = None
    last_tb: str | None = None
    last_attempt = 0
    for attempt in range(1, max_retries + 1):
        last_attempt = attempt
        if attempt > 1:
            err_str = str(last_exc) if last_exc else "unknown error"
            err_type = type(last_exc).__name__ if last_exc else "Unknown"
            await send_ingest_event(
                client,
                callback_url,
                job_id=job_id,
                phase="sources",
                event_type="source.retry_scheduled",
                stage="processing",
                severity="warn",
                message=f"retrying source ingestion (attempt {attempt}/{max_retries}) due to {err_type}: {err_str}",
                source_id=src_id,
                verbosity=verbosity,
                details={
                    "attempt": attempt,
                    "max_attempts": max_retries,
                    "last_error": err_str,
                    "last_error_type": err_type,
                },
            )
        try:
            async with semaphore:
                start_msg = f"starting source attempt {attempt}/{max_retries}"
                if attempt > 1 and last_exc:
                    err_str = str(last_exc)
                    err_type = type(last_exc).__name__
                    start_msg = f"{start_msg} after {err_type}: {err_str}"
                await send_ingest_event(
                    client,
                    callback_url,
                    job_id=job_id,
                    phase="sources",
                    event_type="source.attempt_started",
                    stage="processing",
                    severity="info",
                    message=start_msg,
                    source_id=src_id,
                    verbosity=verbosity,
                    details={
                        "attempt": attempt,
                        "max_attempts": max_retries,
                        "last_error": str(last_exc) if last_exc else None,
                        "last_error_type": (
                            type(last_exc).__name__ if last_exc else None
                        ),
                    },
                )
                per_source_doc_type = (
                    str(source.get("doc_type") or corpus_doc_type or "")
                    .lower()
                    .strip()
                )
                if not per_source_doc_type:
                    raise ValueError(
                        "doc_type is required per source or via metadata.corpus.source_type"
                    )
                if per_source_doc_type not in allowed_doc_types:
                    raise ValueError(
                        f"unsupported doc_type '{per_source_doc_type}', must be one of {sorted(allowed_doc_types)}"
                    )
                if per_source_doc_type == "repo":
                    raise ValueError("repository ingestion is not implemented yet")

                if per_source_doc_type == "pdf":
                    ingested = await process_pdf_source(
                        client=client,
                        callback_url=callback_url,
                        job_id=job_id,
                        source=source,
                        collection=collection,
                        metadata_root=metadata_root,
                        pdfs_root=pdfs_root,
                        config_dir=config_dir,
                        per_source_progress=per_source_progress,
                        metadata_weight=metadata_weight,
                        embed_dim=embed_dim,
                        dense_model=dense_model,
                        chunk_tokens=chunk_tokens,
                        chunk_overlap=chunk_overlap,
                        source_registry=source_registry,
                        topic=topic,
                        corpus_id=corpus_id,
                        shard_count=shard_count,
                        prev_hash=prev_hash,
                        progress_index=idx,
                        store=store,
                        qdrant_url=qdrant_url,
                        attempt=attempt,
                        max_attempts=max_retries,
                        hash_write_lock=hash_write_lock,
                        enable_sparse=enable_sparse,
                        sparse_model=sparse_model,
                        sparse_provider=sparse_provider,
                        sparse_index_on_disk=sparse_index_on_disk,
                        hnsw_m=hnsw_m,
                        hnsw_ef_construct=hnsw_ef_construct,
                        segment_number=segment_number,
                        enable_labeler=enable_labeler,
                        labeler_model=labeler_model,
                        labeler_api_key=labeler_api_key,
                        labeler_conf=labeler_conf,
                        taxonomies=taxonomies,
                        config_fingerprint=config_fingerprint,
                        doc_type=per_source_doc_type,
                        embedding_api_key=embedding_api_key,
                        embedding_base_url=embedding_base_url,
                        verbosity=verbosity,
                    )
                elif per_source_doc_type == "website":
                    ingested = await process_web_source(
                        client=client,
                        callback_url=callback_url,
                        job_id=job_id,
                        source=source,
                        collection=collection,
                        per_source_progress=per_source_progress,
                        metadata_weight=metadata_weight,
                        embed_dim=embed_dim,
                        dense_model=dense_model,
                        chunk_tokens=chunk_tokens,
                        chunk_overlap=chunk_overlap,
                        source_registry=source_registry,
                        topic=topic,
                        corpus_id=corpus_id,
                        shard_count=shard_count,
                        prev_hash=prev_hash,
                        progress_index=idx,
                        store=store,
                        qdrant_url=qdrant_url,
                        attempt=attempt,
                        max_attempts=max_retries,
                        hash_write_lock=hash_write_lock,
                        enable_sparse=enable_sparse,
                        sparse_model=sparse_model,
                        sparse_provider=sparse_provider,
                        sparse_index_on_disk=sparse_index_on_disk,
                        hnsw_m=hnsw_m,
                        hnsw_ef_construct=hnsw_ef_construct,
                        segment_number=segment_number,
                        enable_labeler=enable_labeler,
                        labeler_model=labeler_model,
                        labeler_api_key=labeler_api_key,
                        labeler_conf=labeler_conf,
                        taxonomies=taxonomies,
                        config_fingerprint=config_fingerprint,
                        doc_type=per_source_doc_type,
                        embedding_api_key=embedding_api_key,
                        embedding_base_url=embedding_base_url,
                        verbosity=verbosity,
                    )
                else:
                    raise ValueError(f"unsupported doc_type '{per_source_doc_type or 'unknown'}'")
            return {
                "source_id": src_id,
                "success": True,
                "ingested": ingested,
                "error": None,
            }
        except Exception as exc:
            last_exc = exc
            import traceback
            tb = traceback.format_exc()
            last_tb = tb
            try:
                sys.stderr.write(tb + "\n")
                sys.stderr.flush()
            except Exception:
                pass
            err_str = str(exc)
            err_type = type(exc).__name__
            await send_ingest_event(
                client,
                callback_url,
                job_id=job_id,
                phase="sources",
                event_type="source.attempt_failed",
                stage="processing",
                severity="warn",
                message=f"source attempt failed (attempt {attempt}/{max_retries}) due to {err_type}: {err_str}",
                source_id=src_id,
                verbosity=verbosity,
                details={
                    "attempt": attempt,
                    "max_attempts": max_retries,
                    "last_error": err_str,
                    "last_error_type": err_type,
                    "traceback": tb,
                },
            )
            # Fatal errors (e.g., missing dependencies or unsupported models) should not be retried; fail fast.
            fatal_sparse = (
                isinstance(exc, ValueError)
                and "not supported in SparseTextEmbedding" in err_str
            )
            if isinstance(exc, ImportError) or fatal_sparse:
                await send_ingest_event(
                    client,
                    callback_url,
                    job_id=job_id,
                    phase="sources",
                    event_type="source.fatal_error",
                    stage="failed",
                    severity="error",
                    message=f"fatal error, aborting retries: {err_type}: {err_str}",
                    source_id=src_id,
                    verbosity=verbosity,
                    details={
                        "attempt": attempt,
                        "max_attempts": max_retries,
                        "last_error": err_str,
                        "last_error_type": err_type,
                    },
                    accepted=False,
                )
                await update_job_source(
                    store,
                    job_id,
                    src_id,
                    status="failed",
                    message=err_str,
                    progress=metadata_weight + per_source_progress * (idx + 1),
                )
                return {
                    "source_id": src_id,
                    "success": False,
                    "ingested": False,
                    "error": f"{err_str} | traceback={tb}",
                }
            if attempt == max_retries:
                await send_ingest_event(
                    client,
                    callback_url,
                    job_id=job_id,
                    phase="sources",
                    event_type="source.attempts_exhausted",
                    stage="failed",
                    severity="error",
                    message=f"final attempt failed ({attempt}/{max_retries}) due to {err_type}: {err_str}",
                    source_id=src_id,
                    verbosity=verbosity,
                    details={
                        "attempt": attempt,
                        "max_attempts": max_retries,
                        "last_error": err_str,
                        "last_error_type": err_type,
                    },
                    accepted=False,
                )
                await update_job_source(
                    store,
                    job_id,
                    src_id,
                    status="failed",
                    message=err_str,
                    progress=metadata_weight + per_source_progress * (idx + 1),
                )
                return {
                    "source_id": src_id,
                    "success": False,
                    "ingested": False,
                    "error": f"{err_str} | traceback={tb}",
                }
            if attempt < max_retries:
                await send_ingest_event(
                    client,
                    callback_url,
                    job_id=job_id,
                    phase="sources",
                    event_type="source.retry_scheduled",
                    stage="processing",
                    severity="warn",
                    message=f"scheduling retry {attempt + 1}/{max_retries} after {err_type}: {err_str}",
                    source_id=src_id,
                    verbosity=verbosity,
                    details={
                        "attempt": attempt + 1,
                        "max_attempts": max_retries,
                        "last_error": err_str,
                        "last_error_type": err_type,
                    },
                )
    error_msg = f"{last_exc}" if last_exc else "unknown ingestion error"
    error_type = type(last_exc).__name__ if last_exc else "Unknown"
    await send_ingest_event(
        client,
        callback_url,
        job_id=job_id,
        phase="sources",
        event_type="source.failed",
        stage="failed",
        severity="error",
        message=f"{error_type}: {error_msg}",
        source_id=src_id,
        verbosity=verbosity,
        details={
            "attempt": last_attempt,
            "max_attempts": max_retries,
            "last_error": error_msg,
            "last_error_type": error_type,
            "traceback": last_tb,
        },
        accepted=False,
    )
    await update_job_source(
        store,
        job_id,
        src_id,
        status="failed",
        message=error_msg,
        progress=metadata_weight + per_source_progress * (idx + 1),
    )
    return {
        "source_id": src_id,
        "success": False,
        "ingested": False,
        "error": f"{error_msg} | traceback={last_tb}",
    }
