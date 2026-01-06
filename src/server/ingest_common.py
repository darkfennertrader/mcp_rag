import asyncio
import hashlib
import os
from datetime import datetime, timezone
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import httpx

from .ingest_events import send_ingest_event
from .job_store import JobStore
from .metadata_labeler import label_chunks, run_stub_labeler
from .vector_store import delete_points_by_source, ensure_collection, upsert_points

try:
    from fastembed import SparseTextEmbedding, TextEmbedding
except ImportError:  # pragma: no cover - optional dependency
    SparseTextEmbedding = None
    TextEmbedding = None


def _sha256_hex(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _chunk_text(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    """Whitespace-based chunker to avoid external deps."""
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    i = 0
    while i < len(words):
        chunk_words = words[i : i + max_tokens]
        chunks.append(" ".join(chunk_words))
        if len(chunk_words) < max_tokens:
            break
        i += max(max_tokens - overlap_tokens, 1)
    return chunks


def _stub_embed(text: str, dim: int) -> list[float]:
    """Deterministic stub embedding based on SHA256 digest; avoids network calls."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return [digest[i % len(digest)] / 255.0 for i in range(dim)]


def _stub_sparse_embed(text: str) -> dict[str, list[float] | list[int]]:
    """Deterministic sparse embedding: hash tokens to pseudo indices/values."""
    tokens = text.lower().split()
    if not tokens:
        return {"indices": [], "values": []}
    indices: list[int] = []
    values: list[float] = []
    for tok in tokens:
        h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest(), 16)
        indices.append(h % 65536)
        values.append((h % 997) / 997.0)
    return {"indices": indices, "values": values}


def _fastembed_providers(prefer_gpu: bool = True) -> list[str]:
    """Select ONNXRuntime providers, preferring GPU when available."""
    try:
        import onnxruntime as ort
    except Exception:
        return ["CPUExecutionProvider"]

    available = ort.get_available_providers()
    providers: list[str] = []
    if prefer_gpu:
        if "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
    if "CPUExecutionProvider" in available:
        providers.append("CPUExecutionProvider")
    return providers or ["CPUExecutionProvider"]


async def _compute_dense_embeddings(
    *,
    chunks: list[str],
    dim: int,
    model: str,
    api_key: str | None,
    client: httpx.AsyncClient,
    base_url: str | None = None,
    source_id: str | None = None,
    warn_on_stub: bool = False,
) -> tuple[list[list[float]], str, int]:
    """Compute dense embeddings using stub, OpenAI, or FastEmbed based on config."""
    if not chunks:
        return [], "stub", dim

    model_norm = (model or "").strip().lower()
    openai_markers = ("text-embedding-3", "text-embedding-ada-002", "ada-002")

    def use_stub(_: str, __: str | None) -> bool:
        return not model_norm or model_norm == "stub"

    def use_openai(_: str, key: str | None) -> bool:
        return bool(key) and any(marker in model_norm for marker in openai_markers)

    def use_fastembed(_: str, __: str | None) -> bool:
        return True

    strategies = [
        ("stub", use_stub),
        ("openai", use_openai),
        ("fastembed", use_fastembed),
    ]

    provider = next(name for name, pred in strategies if pred(model_norm, api_key))

    if provider == "stub":
        if warn_on_stub:
            print(
                f"[dense-embed] source={source_id or 'unknown'}: dense_model not set or stub; using deterministic stub embeddings."
            )
        return [_stub_embed(chunk, dim) for chunk in chunks], "stub", dim

    if provider == "openai":
        if warn_on_stub:
            print(
                f"[dense-embed] source={source_id or 'unknown'}: using OpenAI dense embeddings model={model}."
            )

        url = (base_url or "").strip() or "https://api.openai.com/v1/embeddings"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {"input": chunks, "model": model}
        resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
        embeddings_raw = data.get("data") or []
        if len(embeddings_raw) != len(chunks):
            raise ValueError("dense embedding response count does not match chunk count")
        vectors: list[list[float]] = []
        for item in embeddings_raw:
            emb = item.get("embedding")
            if emb is None:
                raise ValueError("dense embedding response missing embedding field")
            vectors.append([float(x) for x in emb])
        actual_dim = len(vectors[0]) if vectors else dim
        return vectors, "openai", actual_dim

    # FastEmbed dense fallback.
    if TextEmbedding is None:
        if warn_on_stub:
            print(
                f"[dense-embed] source={source_id or 'unknown'}: fastembed not installed; falling back to stub embeddings."
            )
        return [_stub_embed(chunk, dim) for chunk in chunks], "stub", dim

    cache_dir = os.environ.get("FASTEMBED_CACHE_PATH", "/app/artifacts/models")
    providers = _fastembed_providers()
    embedder = TextEmbedding(
        model_name=model,
        cache_dir=cache_dir,
        providers=providers,
    )
    vectors: list[list[float]] = []
    for emb in embedder.embed(chunks):
        vectors.append([float(x) for x in emb])
    actual_dim = getattr(embedder, "embedding_size", None) or (len(vectors[0]) if vectors else dim)
    if warn_on_stub:
        print(
            f"[dense-embed] source={source_id or 'unknown'}: using FastEmbed dense model={model} with cache_dir={cache_dir} providers={providers}."
        )
    return vectors, "fastembed", int(actual_dim)


def _compute_sparse_embeddings(
    chunks: list[str], provider: str | None, model: str | None
) -> list[dict[str, list[int] | list[float]]]:
    if not chunks:
        return []
    provider = (provider or "").lower()
    if provider == "fastembed":
        if SparseTextEmbedding is None:  # pragma: no cover - optional dependency
            raise ImportError(
                "fastembed is required for sparse embeddings (set SPARSE_PROVIDER=fastembed)"
            )
        cache_dir = os.environ.get("FASTEMBED_CACHE_PATH", "/app/artifacts/models")
        providers = _fastembed_providers()
        embedder = SparseTextEmbedding(
            model_name=model or "Qdrant/bm25",
            cache_dir=cache_dir,
            providers=providers,
        )
        if providers:
            print(
                f"[sparse-embed] provider=fastembed model={model or 'Qdrant/bm25'} providers={providers}"
            )
        vectors: list[dict[str, list[int] | list[float]]] = []
        for emb in embedder.embed(chunks):
            indices_attr = getattr(emb, "indices", None)
            if indices_attr is None:
                indices_attr = getattr(emb, "index", None)
            values_attr = getattr(emb, "values", None)
            if indices_attr is None or values_attr is None:
                raise ValueError("fastembed sparse embedding missing indices/values")
            indices = (
                indices_attr.tolist() if hasattr(indices_attr, "tolist") else list(indices_attr)
            )
            values = (
                values_attr.tolist() if hasattr(values_attr, "tolist") else list(values_attr)
            )
            vectors.append(
                {
                    "indices": [int(i) for i in indices],
                    "values": [float(v) for v in values],
                }
            )
        return vectors
    # Default stub sparse embedding.
    return [_stub_sparse_embed(chunk) for chunk in chunks]


def _with_attempt(
    extra: dict[str, Any] | None, attempt: int, max_attempts: int | None
) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    if extra:
        payload.update(extra)
    payload["attempt"] = attempt
    if max_attempts is not None:
        payload["max_attempts"] = max_attempts
    return payload


def _attempt_prefix(attempt: int, max_attempts: int | None) -> str:
    if max_attempts is None:
        return f"(attempt {attempt}) "
    return f"(attempt {attempt}/{max_attempts}) "


async def update_job_source(
    store: JobStore,
    job_id: str,
    source_id: str,
    *,
    status: str,
    message: str,
    progress: float | None = None,
) -> None:
    """Patch job state for a single source and bubble progress to the job."""
    job = await store.get_job(job_id)
    if not job:
        return
    now = datetime.now(timezone.utc)
    job.updated_at = now
    for src in job.sources:
        if src.source_id == source_id:
            src.status = status  # type: ignore[attr-defined]
            src.message = message
            src.updated_at = now
            if progress is not None:
                src.progress = progress
                job.progress = max(job.progress, progress)
            break
    if status == "failed":
        job.status = "failed"  # type: ignore[attr-defined]
    await store.update_job(job)


async def upsert_chunks(
    *,
    client: httpx.AsyncClient,
    callback_url: str,
    job_id: str,
    collection: str,
    points: list[dict[str, Any]],
    shard_count: int,
    enable_sparse: bool,
    sparse_index_on_disk: bool,
    hnsw_m: int | None,
    hnsw_ef_construct: int | None,
    segment_number: int | None,
    embed_dim: int,
    actual_embed_dim: int | None,
    qdrant_url: str,
    source_id: str,
    verbosity: str,
    attempt_prefix: str,
    attempt: int,
    max_attempts: int | None,
    doc_type: str | None = None,
) -> None:
    await send_ingest_event(
        client,
        callback_url,
        job_id=job_id,
        phase="sources",
        event_type="source.upsert_started",
        stage="processing",
        severity="info",
        message=f"{attempt_prefix}ingestion in progress: upsert started",
        source_id=source_id,
        verbosity=verbosity,
        details=_with_attempt({"chunks": len(points), "doc_type": doc_type}, attempt, max_attempts),
    )
    try:
        await ensure_collection(
            client,
            qdrant_url,
            collection,
            actual_embed_dim or embed_dim,
            enable_sparse=enable_sparse,
            shard_number=shard_count,
            sparse_on_disk=sparse_index_on_disk,
            hnsw_m=hnsw_m,
            hnsw_ef_construct=hnsw_ef_construct,
            segment_number=segment_number,
        )
        await upsert_points(client, qdrant_url, collection, points)
    except Exception as exc:
        await send_ingest_event(
            client,
            callback_url,
            job_id=job_id,
            phase="sources",
            event_type="source.upsert_failed",
            stage="failed",
            severity="error",
            message=f"{attempt_prefix}upsert failed: {exc}",
            source_id=source_id,
            verbosity=verbosity,
            details=_with_attempt({"error": str(exc), "doc_type": doc_type}, attempt, max_attempts),
            accepted=False,
        )
        raise


async def maybe_delete_stale_vectors(
    *,
    client: httpx.AsyncClient,
    callback_url: str,
    job_id: str,
    collection: str,
    source_id: str,
    prev_hash: str | None,
    content_hash: str,
    effective_hash: str,
    qdrant_url: str,
    verbosity: str,
    attempt_prefix: str,
    attempt: int,
    max_attempts: int | None,
    doc_type: str | None = None,
) -> None:
    if not prev_hash or prev_hash == effective_hash:
        return
    await send_ingest_event(
        client,
        callback_url,
        job_id=job_id,
        phase="sources",
        event_type="source.stale_vectors_detected",
        stage="processing",
        severity="info",
        message=f"{attempt_prefix}stale vectors detected; deleting before reingest",
        source_id=source_id,
        verbosity=verbosity,
        details=_with_attempt(
            {
                "previous_hash": prev_hash,
                "content_hash": content_hash,
                "effective_hash": effective_hash,
                "doc_type": doc_type,
            },
            attempt,
            max_attempts,
        ),
    )
    try:
        await delete_points_by_source(client, qdrant_url, collection, source_id)
    except Exception as exc:
        await send_ingest_event(
            client,
            callback_url,
            job_id=job_id,
            phase="sources",
            event_type="source.delete_stale_failed",
            stage="failed",
            severity="error",
            message=f"{attempt_prefix}failed deleting stale vectors: {exc}",
            source_id=source_id,
            verbosity=verbosity,
            details=_with_attempt(
                {"previous_hash": prev_hash, "content_hash": content_hash, "doc_type": doc_type},
                attempt,
                max_attempts,
            ),
            accepted=False,
        )
        raise
    await send_ingest_event(
        client,
        callback_url,
        job_id=job_id,
        phase="sources",
        event_type="source.delete_stale_completed",
        stage="processing",
        severity="info",
        message=f"{attempt_prefix}stale vectors removed; continuing ingest",
        source_id=source_id,
        verbosity=verbosity,
        details=_with_attempt(
            {"previous_hash": prev_hash, "content_hash": content_hash, "doc_type": doc_type},
            attempt,
            max_attempts,
        ),
    )


def build_points_payload(
    *,
    chunks: list[str],
    dense_embeddings: list[list[float]],
    sparse_embeddings: list[dict[str, list[int] | list[float]]] | None,
    source_id: str,
    corpus_id: str,
    content_hash: str,
    effective_hash: str,
    labels_per_chunk: list[dict[str, list[str]]] | None,
    labeler_model: str | None,
    doc_type: str | None = None,
) -> list[dict[str, Any]]:
    points = []
    for idx, (chunk, vector) in enumerate(zip(chunks, dense_embeddings)):
        point_id = str(uuid5(NAMESPACE_URL, f"{source_id}-{idx}"))
        vectors_payload: dict[str, Any] = {"dense": vector}
        if sparse_embeddings is not None and sparse_embeddings:
            try:
                vectors_payload["sparse"] = sparse_embeddings[idx]
            except Exception as exc:
                raise ValueError(f"sparse embeddings missing for chunk index {idx}") from exc
        payload: dict[str, Any] = {
            "source_id": source_id,
            "corpus_id": corpus_id,
            "chunk_index": idx,
            "text": chunk,
            "content_hash": content_hash,
            "effective_hash": effective_hash,
        }
        if doc_type:
            payload["doc_type"] = doc_type
        if labels_per_chunk:
            payload["metadata_labels"] = (
                labels_per_chunk[idx]
                if idx < len(labels_per_chunk)
                else labels_per_chunk[-1]
            )
            payload["labeler_model"] = labeler_model or "stub"
        points.append(
            {
                "id": point_id,
                "vectors": vectors_payload,
                "payload": payload,
            }
        )
    return points


async def run_labeler(
    *,
    chunks: list[str],
    manual_meta: dict[str, Any],
    taxonomies: dict[str, Any],
    labeler_model: str | None,
    labeler_api_key: str | None,
    labeler_conf: dict[str, Any] | None,
    client: httpx.AsyncClient,
    callback_url: str,
    job_id: str,
    source_id: str,
    attempt_prefix: str,
    attempt: int,
    max_attempts: int | None,
    doc_type: str | None,
    version_from_manifest: str | None,
    verbosity: str,
) -> list[dict[str, list[str]]]:
    labels_per_chunk: list[dict[str, list[str]]] = []
    if not chunks:
        return labels_per_chunk

    use_stub_labeler = (
        not labeler_api_key
        or not labeler_model
        or str(labeler_model).lower() == "stub"
    )
    try:
        await send_ingest_event(
            client,
            callback_url,
            job_id=job_id,
            phase="sources",
            event_type="source.labeling_started",
            stage="processing",
            severity="info",
            message=f"{attempt_prefix}metadata labeling started",
            source_id=source_id,
            verbosity=verbosity,
            details=_with_attempt({"chunks": len(chunks)}, attempt, max_attempts),
        )
        if use_stub_labeler:
            labels_per_chunk = [
                run_stub_labeler(
                    chunk,
                    manual_meta,
                    taxonomies,
                    doc_type=doc_type,
                    version=version_from_manifest,
                )
                for chunk in chunks
            ]
        else:
            labels_per_chunk = await label_chunks(
                chunks=chunks,
                manual_meta=manual_meta,
                taxonomies=taxonomies,
                model=labeler_model or "gpt-5.1",
                api_key=labeler_api_key or "",
                client=client,
                labeler_conf=labeler_conf,
                doc_type=doc_type,
                version=version_from_manifest,
            )
        await send_ingest_event(
            client,
            callback_url,
            job_id=job_id,
            phase="sources",
            event_type="source.labeling_completed",
            stage="processing",
            severity="info",
            message=f"{attempt_prefix}metadata labeling completed",
            source_id=source_id,
            verbosity=verbosity,
            details=_with_attempt(
                {
                    "chunks": len(chunks),
                    "labeler_model": labeler_model or ("stub" if use_stub_labeler else None),
                    "labeler_mode": "stub" if use_stub_labeler else "openai",
                },
                attempt,
                max_attempts,
            ),
        )
    except Exception as exc:
        import traceback

        tb = traceback.format_exc()
        print(tb)
        await send_ingest_event(
            client,
            callback_url,
            job_id=job_id,
            phase="sources",
            event_type="source.labeling_failed",
            stage="failed",
            severity="error",
            message=f"{attempt_prefix}metadata labeling failed: {exc}",
            source_id=source_id,
            verbosity=verbosity,
            details=_with_attempt({"error": str(exc), "traceback": tb}, attempt, max_attempts),
            accepted=False,
        )
        raise
    return labels_per_chunk
