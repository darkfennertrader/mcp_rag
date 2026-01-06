import asyncio
import io
import os
import traceback
from pathlib import Path
from typing import Any, Optional

import httpx

from .ingest_common import (
    _attempt_prefix,
    _chunk_text,
    _compute_dense_embeddings,
    _compute_sparse_embeddings,
    _sha256_hex,
    _with_attempt,
    build_points_payload,
    maybe_delete_stale_vectors,
    run_labeler,
    update_job_source,
    upsert_chunks,
)
from .ingest_events import send_ingest_event
from .job_store import JobStore
from .source_registry import SourceRegistry

try:
    import pypdf
except ImportError:  # pragma: no cover
    pypdf = None


def _extract_pdf_text(content: bytes) -> str:
    if pypdf is None:
        raise ImportError("pypdf is required for PDF ingestion; install via pip")
    reader = pypdf.PdfReader(io.BytesIO(content))
    texts: list[str] = []
    for page in reader.pages:
        try:
            texts.append(page.extract_text() or "")
        except Exception:
            texts.append("")
    return "\n".join(texts)


def _resolve_candidate(
    raw: str | Path,
    *,
    metadata_root: Path,
    pdfs_root: Path,
    config_dir: Path | None,
) -> Path:
    candidate = Path(raw)
    if not candidate.is_absolute():
        if config_dir:
            c = (config_dir / candidate).resolve()
            if c.exists():
                return c
        candidate = (pdfs_root / candidate).resolve()
        if candidate.exists():
            return candidate
        candidate = (metadata_root / Path(raw)).resolve()
    return candidate


async def load_pdf_bytes(
    source: dict[str, Any],
    *,
    metadata_root: Path,
    pdfs_root: Path,
    config_dir: Path | None,
    client: httpx.AsyncClient,
) -> bytes:
    path_or_url = source.get("path") or source.get("uri")
    manual_meta = source.get("manual_metadata") or {}
    title = manual_meta.get("title")

    if path_or_url:
        if str(path_or_url).startswith(("http://", "https://")):
            resp = await client.get(path_or_url)
            resp.raise_for_status()
            return resp.content
        path = _resolve_candidate(
            Path(path_or_url),
            metadata_root=metadata_root,
            pdfs_root=pdfs_root,
            config_dir=config_dir,
        )
        if not path.exists():
            raise FileNotFoundError(f"pdf not found: {path}")
        return path.read_bytes()

    candidates: list[str] = []
    if title:
        candidates.append(title if title.lower().endswith(".pdf") else f"{title}.pdf")
    if source.get("id"):
        candidates.extend([str(source["id"]), f"{source['id']}.pdf"])

    tried: list[Path] = []
    for cand in candidates:
        path = _resolve_candidate(
            cand,
            metadata_root=metadata_root,
            pdfs_root=pdfs_root,
            config_dir=config_dir,
        )
        tried.append(path)
        if path.exists():
            return path.read_bytes()

    if config_dir and config_dir.exists():
        pdfs = list(config_dir.glob("*.pdf"))
        if len(pdfs) == 1:
            return pdfs[0].read_bytes()

    raise FileNotFoundError(f"pdf not found. Tried: {', '.join(str(p) for p in tried)}")


async def process_pdf_source(
    *,
    client: httpx.AsyncClient,
    callback_url: str,
    job_id: str,
    source: dict[str, Any],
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
    prev_hash: Optional[str],
    progress_index: int,
    store: JobStore,
    qdrant_url: str,
    attempt: int = 1,
    max_attempts: int | None = None,
    hash_write_lock: asyncio.Lock | None = None,
    enable_sparse: bool = True,
    sparse_model: str | None = None,
    sparse_provider: str | None = None,
    sparse_index_on_disk: bool = True,
    hnsw_m: int | None = None,
    hnsw_ef_construct: int | None = None,
    segment_number: int | None = None,
    enable_labeler: bool = True,
    labeler_model: str | None = None,
    labeler_api_key: str | None = None,
    labeler_conf: dict[str, Any] | None = None,
    taxonomies: dict[str, Any] | None = None,
    config_fingerprint: str | None = None,
    doc_type: str | None = None,
    embedding_api_key: str | None = None,
    embedding_base_url: str | None = None,
    verbosity: str = "normal",
) -> bool:
    source_id = source.get("id") or "unknown"
    manual_meta = source.get("manual_metadata") or {}
    taxonomies = taxonomies or {}
    doc_type = doc_type.lower() if isinstance(doc_type, str) else None
    version_from_manifest = (
        str(manual_meta.get("version")) if manual_meta.get("version") is not None else None
    )
    attempt_prefix = _attempt_prefix(attempt, max_attempts)
    await send_ingest_event(
        client,
        callback_url,
        job_id=job_id,
        phase="sources",
        event_type="source.fetch_started",
        stage="processing",
        severity="info",
        message=f"{attempt_prefix}ingestion in progress: fetch started (doc_type={doc_type or 'pdf'})",
        source_id=source_id,
        verbosity=verbosity,
        details=_with_attempt({"doc_type": doc_type}, attempt, max_attempts),
    )
    await update_job_source(
        store,
        job_id,
        source_id,
        status="processing",
        message="fetching pdf",
        progress=metadata_weight + per_source_progress * progress_index,
    )

    raw_bytes = await load_pdf_bytes(
        source,
        metadata_root=metadata_root,
        pdfs_root=pdfs_root,
        config_dir=config_dir,
        client=client,
    )
    content_hash = _sha256_hex(raw_bytes)
    hash_parts = [content_hash]
    if config_fingerprint is not None:
        hash_parts.append(config_fingerprint)
    if doc_type:
        hash_parts.append(doc_type)
    effective_hash = _sha256_hex(":".join(hash_parts))

    if prev_hash and prev_hash == effective_hash:
        await update_job_source(
            store,
            job_id,
            source_id,
            status="succeeded",
            message="no changes detected; skipped",
            progress=metadata_weight + per_source_progress * (progress_index + 1),
        )
        await send_ingest_event(
            client,
            callback_url,
            job_id=job_id,
            phase="sources",
            event_type="source.skipped_unchanged",
            stage="completed",
            severity="info",
            message=f"{attempt_prefix}source unchanged; skipped ingestion",
            source_id=source_id,
            verbosity=verbosity,
            details=_with_attempt(
                {
                    "content_hash": content_hash,
                    "effective_hash": effective_hash,
                },
                attempt,
                max_attempts,
            ),
            accepted=False,
        )
        return False

    await maybe_delete_stale_vectors(
        client=client,
        callback_url=callback_url,
        job_id=job_id,
        collection=collection,
        source_id=source_id,
        prev_hash=prev_hash,
        content_hash=content_hash,
        effective_hash=effective_hash,
        qdrant_url=qdrant_url,
        verbosity=verbosity,
        attempt_prefix=attempt_prefix,
        attempt=attempt,
        max_attempts=max_attempts,
    )

    await send_ingest_event(
        client,
        callback_url,
        job_id=job_id,
        phase="sources",
        event_type="source.chunking_started",
        stage="processing",
        severity="info",
        message=f"{attempt_prefix}ingestion in progress: chunking started",
        source_id=source_id,
        verbosity=verbosity,
        details=_with_attempt({"content_hash": content_hash, "doc_type": doc_type}, attempt, max_attempts),
    )

    text = _extract_pdf_text(raw_bytes)
    if not text.strip():
        raise ValueError(f"no text extracted for source '{source_id}'")

    chunks = _chunk_text(text, chunk_tokens, chunk_overlap)
    if not chunks:
        raise ValueError(f"chunking produced no chunks for source '{source_id}'")

    labels_per_chunk: list[dict[str, list[str]]] = []
    if enable_labeler:
        labels_per_chunk = await run_labeler(
            chunks=chunks,
            manual_meta=manual_meta,
            taxonomies=taxonomies,
            labeler_model=labeler_model,
            labeler_api_key=labeler_api_key,
            labeler_conf=labeler_conf,
            client=client,
            callback_url=callback_url,
            job_id=job_id,
            source_id=source_id,
            attempt_prefix=attempt_prefix,
            attempt=attempt,
            max_attempts=max_attempts,
            doc_type=doc_type,
            version_from_manifest=version_from_manifest,
            verbosity=verbosity,
        )

    await send_ingest_event(
        client,
        callback_url,
        job_id=job_id,
        phase="sources",
        event_type="source.dense_embedding_started",
        stage="processing",
        severity="info",
        message=f"{attempt_prefix}dense embedding started",
        source_id=source_id,
        verbosity=verbosity,
        details=_with_attempt({"chunks": len(chunks), "doc_type": doc_type}, attempt, max_attempts),
    )
    dense_embeddings, dense_provider, actual_embed_dim = await _compute_dense_embeddings(
        chunks=chunks,
        dim=embed_dim,
        model=dense_model,
        api_key=embedding_api_key,
        client=client,
        base_url=embedding_base_url,
        source_id=source_id,
        warn_on_stub=True,
    )
    await send_ingest_event(
        client,
        callback_url,
        job_id=job_id,
        phase="sources",
        event_type="source.dense_embedding_completed",
        stage="processing",
        severity="info",
        message=f"{attempt_prefix}dense embedding completed",
        source_id=source_id,
        verbosity=verbosity,
        details=_with_attempt(
            {
                "chunks": len(chunks),
                "dense_model": dense_model,
                "dense_provider": dense_provider,
                "embed_dim": actual_embed_dim,
                "doc_type": doc_type,
            },
            attempt,
            max_attempts,
        ),
    )

    sparse_embeddings: list[dict[str, list[int] | list[float]]] = []
    if enable_sparse:
        await send_ingest_event(
            client,
            callback_url,
            job_id=job_id,
            phase="sources",
            event_type="source.sparse_embedding_started",
            stage="processing",
            severity="info",
            message=f"{attempt_prefix}sparse embedding started",
            source_id=source_id,
            verbosity=verbosity,
            details=_with_attempt({"chunks": len(chunks), "doc_type": doc_type}, attempt, max_attempts),
        )
        sparse_embeddings = _compute_sparse_embeddings(chunks, sparse_provider, sparse_model)
    await send_ingest_event(
        client,
        callback_url,
        job_id=job_id,
        phase="sources",
        event_type="source.sparse_embedding_completed",
        stage="processing",
        severity="info",
        message=f"{attempt_prefix}sparse embedding completed",
        source_id=source_id,
        verbosity=verbosity,
        details=_with_attempt({"chunks": len(chunks), "doc_type": doc_type}, attempt, max_attempts),
        )

    points = build_points_payload(
        chunks=chunks,
        dense_embeddings=dense_embeddings,
        sparse_embeddings=sparse_embeddings if enable_sparse else None,
        source_id=source_id,
        corpus_id=corpus_id,
        content_hash=content_hash,
        effective_hash=effective_hash,
        labels_per_chunk=labels_per_chunk if enable_labeler else None,
        labeler_model=labeler_model,
        doc_type=doc_type,
    )

    await upsert_chunks(
        client=client,
        callback_url=callback_url,
        job_id=job_id,
        collection=collection,
        points=points,
        shard_count=shard_count,
        enable_sparse=enable_sparse,
        sparse_index_on_disk=sparse_index_on_disk,
        hnsw_m=hnsw_m,
        hnsw_ef_construct=hnsw_ef_construct,
        segment_number=segment_number,
        embed_dim=embed_dim,
        actual_embed_dim=actual_embed_dim,
        qdrant_url=qdrant_url,
        source_id=source_id,
        verbosity=verbosity,
        attempt_prefix=attempt_prefix,
        attempt=attempt,
        max_attempts=max_attempts,
        doc_type=doc_type,
    )

    if hash_write_lock:
        async with hash_write_lock:
            await source_registry.write_source_hash(topic, source_id, effective_hash)
    else:
        await source_registry.write_source_hash(topic, source_id, effective_hash)

    await update_job_source(
        store,
        job_id,
        source_id,
        status="succeeded",
        message="ingested to qdrant",
        progress=metadata_weight + per_source_progress * (progress_index + 1),
    )
    await send_ingest_event(
        client,
        callback_url,
        job_id=job_id,
        phase="sources",
        event_type="source.completed",
        stage="completed",
        severity="info",
        message=f"{attempt_prefix}source ingestion completed",
        source_id=source_id,
        verbosity=verbosity,
        details=_with_attempt(
            {
                "chunks": len(points),
                "content_hash": content_hash,
                "effective_hash": effective_hash,
                "labeler_model": labeler_model,
                "doc_type": doc_type,
            },
            attempt,
            max_attempts,
        ),
    )
    return True


async def probe_pdf_effective_hash(
    *,
    source: dict[str, Any],
    metadata_root: Path,
    pdfs_root: Path,
    config_dir: Path | None,
    config_fingerprint: str,
    client: httpx.AsyncClient,
    doc_type: str | None,
) -> str | None:
    """Best-effort hash probe to support fast-path skip checks."""
    try:
        raw_bytes = await load_pdf_bytes(
            source,
            metadata_root=metadata_root,
            pdfs_root=pdfs_root,
            config_dir=config_dir,
            client=client,
        )
    except Exception:
        return None
    content_hash = _sha256_hex(raw_bytes)
    return _sha256_hex(f"{content_hash}:{config_fingerprint}:{doc_type or ''}")
