import asyncio
import json
import os
from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import urlparse

import httpx

from scraping.config_loader import normalize_domain
from scraping.crawl import crawl_and_clean
from scraping.site_configs import STRATEGIES
from scraping.strategies.base import SiteStrategy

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


def _env_int(name: str, default: int) -> int:
    try:
        raw = os.getenv(name)
        if raw is None:
            return default
        return int(raw)
    except Exception:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return str(raw).lower() not in {"false", "0", "no"}


DEFAULT_DEPTH = _env_int("SCRAPE_DEFAULT_DEPTH", 0)
DEFAULT_MAX_PAGES = _env_int("SCRAPE_DEFAULT_MAX_PAGES", 10)
DEFAULT_MAX_LINKS_PER_PAGE = _env_int("SCRAPE_DEFAULT_MAX_LINKS_PER_PAGE", 20)
DEFAULT_SAME_DOMAIN = _env_bool("SCRAPE_DEFAULT_SAME_DOMAIN", True)
DEFAULT_MODE = os.getenv("SCRAPE_DEFAULT_MODE", "auto").strip() or "auto"
DEFAULT_LINK_SELECTION_HINT = os.getenv("SCRAPE_DEFAULT_LINK_SELECTION_HINT", "") or ""
DEFAULT_CLEANING_HINT = os.getenv("SCRAPE_DEFAULT_CLEANING_HINT", "") or ""
SCRAPE_TIMEOUT_SECONDS = _env_int("SCRAPE_TIMEOUT_SECONDS", 60)


@dataclass
class ScrapingRuntimeConfig:
    start_url: str
    depth: int
    link_selection_hint: str
    cleaning_hint: str
    same_domain: bool
    max_pages: int
    max_links_per_page: int
    mode: str
    strategy_key: str
    raw_config: dict[str, Any]


def _coerce_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _coerce_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() not in {"false", "0", "no"}
    return default


def _build_scraping_runtime_config(source: dict[str, Any]) -> ScrapingRuntimeConfig:
    manual_meta = source.get("manual_metadata") or {}
    start_url = manual_meta.get("start_url") or source.get("uri")
    if not start_url:
        raise ValueError("website source missing required start_url/uri")

    depth = _coerce_int(manual_meta.get("depth"), DEFAULT_DEPTH)
    link_hint = str(manual_meta.get("link_selection_hint") or DEFAULT_LINK_SELECTION_HINT)
    cleaning_hint = str(manual_meta.get("cleaning_hint") or DEFAULT_CLEANING_HINT)
    same_domain = _coerce_bool(manual_meta.get("same_domain"), DEFAULT_SAME_DOMAIN)
    max_pages = _coerce_int(manual_meta.get("max_pages"), DEFAULT_MAX_PAGES)
    max_links_per_page = _coerce_int(
        manual_meta.get("max_links_per_page"),
        DEFAULT_MAX_LINKS_PER_PAGE,
    )
    mode = str(manual_meta.get("mode") or DEFAULT_MODE).strip() or "auto"
    domain = normalize_domain(urlparse(start_url).netloc)
    strategy_key = manual_meta.get("strategy_key") or domain

    raw_config = {
        "start_url": start_url,
        "depth": depth,
        "link_selection_hint": link_hint,
        "cleaning_hint": cleaning_hint,
        "same_domain": same_domain,
        "max_pages": max_pages,
        "max_links_per_page": max_links_per_page,
        "mode": mode,
        "strategy_key": strategy_key,
        "manual_metadata": manual_meta,
    }

    return ScrapingRuntimeConfig(
        start_url=start_url,
        depth=depth,
        link_selection_hint=link_hint,
        cleaning_hint=cleaning_hint,
        same_domain=same_domain,
        max_pages=max_pages,
        max_links_per_page=max_links_per_page,
        mode=mode,
        strategy_key=strategy_key,
        raw_config=raw_config,
    )


def _strategy_for(cfg: ScrapingRuntimeConfig) -> SiteStrategy | None:
    if cfg.strategy_key in STRATEGIES:
        return STRATEGIES[cfg.strategy_key]
    domain_key = normalize_domain(urlparse(cfg.start_url).netloc)
    if domain_key and domain_key in STRATEGIES:
        return STRATEGIES[domain_key]
    return STRATEGIES.get("default")


def _run_scrape_sync(
    cfg: ScrapingRuntimeConfig,
    strategy: SiteStrategy | None,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    strategy_filter = getattr(strategy, "filter_candidates", None)
    strategy_prep = getattr(strategy, "prep_page", None)
    mutate = getattr(strategy, "mutate_config", None)

    runtime_cfg = {
        "start_url": cfg.start_url,
        "depth": cfg.depth,
        "link_selection_hint": cfg.link_selection_hint,
        "cleaning_hint": cfg.cleaning_hint,
        "same_domain": cfg.same_domain,
        "max_pages": cfg.max_pages,
        "max_links_per_page": cfg.max_links_per_page,
        "mode": cfg.mode,
        "strategy_key": cfg.strategy_key,
        "strategy_used": strategy.__class__.__name__ if strategy else None,
        "manual_metadata": cfg.raw_config.get("manual_metadata"),
    }
    if callable(mutate):
        try:
            runtime_cfg = mutate(dict(runtime_cfg))
        except Exception:
            # If mutate fails, keep the base config.
            runtime_cfg = dict(runtime_cfg)

    start_url = runtime_cfg.get("start_url") or cfg.start_url
    depth = _coerce_int(runtime_cfg.get("depth"), cfg.depth)
    link_hint = runtime_cfg.get("link_selection_hint") or cfg.link_selection_hint
    cleaning_hint = runtime_cfg.get("cleaning_hint") or cfg.cleaning_hint
    same_domain = _coerce_bool(runtime_cfg.get("same_domain"), cfg.same_domain)
    max_pages = _coerce_int(runtime_cfg.get("max_pages"), cfg.max_pages)
    max_links_per_page = _coerce_int(runtime_cfg.get("max_links_per_page"), cfg.max_links_per_page)
    mode = str(runtime_cfg.get("mode") or cfg.mode).strip() or "auto"

    results = crawl_and_clean(
        start_url=start_url,
        depth=depth,
        max_pages=max_pages,
        same_domain=same_domain,
        max_links_per_page=max_links_per_page,
        link_selection_hint=link_hint,
        cleaning_hint=cleaning_hint,
        filter_candidates=strategy_filter,
        prep_page=strategy_prep,
        mode=mode,
    )

    combined_parts: list[str] = []
    for url, text in sorted(results.items()):
        cleaned = text.strip()
        if cleaned:
            combined_parts.append(f"[URL: {url}]\n{cleaned}")
    combined_text = "\n\n".join(combined_parts).strip()

    stats = {
        "pages_fetched": len(results),
        "pages_kept": len(results),
        "skipped_pages": 0,
        "total_chars": len(combined_text),
        "max_pages": max_pages,
    }

    final_config = {
        **runtime_cfg,
        "start_url": start_url,
        "depth": depth,
        "link_selection_hint": link_hint,
        "cleaning_hint": cleaning_hint,
        "same_domain": same_domain,
        "max_pages": max_pages,
        "max_links_per_page": max_links_per_page,
        "mode": mode,
    }

    return combined_text, stats, final_config


async def _scrape_in_thread(cfg: ScrapingRuntimeConfig) -> tuple[str, dict[str, Any], dict[str, Any], str]:
    strategy = _strategy_for(cfg)
    try:
        combined_text, stats, final_config = await asyncio.wait_for(
            asyncio.to_thread(_run_scrape_sync, cfg, strategy),
            timeout=SCRAPE_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError as exc:
        raise TimeoutError(f"scraping timed out after {SCRAPE_TIMEOUT_SECONDS}s") from exc
    return combined_text, stats, final_config, strategy.__class__.__name__ if strategy else "default"


async def process_web_source(
    *,
    client: httpx.AsyncClient,
    callback_url: str,
    job_id: str,
    source: dict[str, Any],
    collection: str,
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
    scraping_cfg = _build_scraping_runtime_config(source)

    await send_ingest_event(
        client,
        callback_url,
        job_id=job_id,
        phase="sources",
        event_type="source.fetch_started",
        stage="processing",
        severity="info",
        message=f"{attempt_prefix}ingestion in progress: fetch started (doc_type={doc_type or 'website'})",
        source_id=source_id,
        verbosity=verbosity,
        details=_with_attempt(
            {
                "start_url": scraping_cfg.start_url,
                "strategy_key": scraping_cfg.strategy_key,
                "doc_type": doc_type,
            },
            attempt,
            max_attempts,
        ),
    )
    await update_job_source(
        store,
        job_id,
        source_id,
        status="processing",
        message="fetching website",
        progress=metadata_weight + per_source_progress * progress_index,
    )

    try:
        combined_text, stats, final_scrape_config, strategy_used = await _scrape_in_thread(scraping_cfg)
    except Exception as exc:
        await send_ingest_event(
            client,
            callback_url,
            job_id=job_id,
            phase="sources",
            event_type="source.fetch_failed",
            stage="processing",
            severity="warn",
            message=f"{attempt_prefix}fetch failed: {exc}",
            source_id=source_id,
            verbosity=verbosity,
            details=_with_attempt(
                {
                    "start_url": scraping_cfg.start_url,
                    "strategy_key": scraping_cfg.strategy_key,
                    "error": str(exc),
                    "doc_type": doc_type,
                },
                attempt,
                max_attempts,
            ),
            accepted=False,
        )
        raise

    if not combined_text.strip():
        await update_job_source(
            store,
            job_id,
            source_id,
            status="succeeded",
            message="no text extracted; skipped",
            progress=metadata_weight + per_source_progress * (progress_index + 1),
        )
        await send_ingest_event(
            client,
            callback_url,
            job_id=job_id,
            phase="sources",
            event_type="source.skipped_empty",
            stage="completed",
            severity="warn",
            message=f"{attempt_prefix}no text extracted; skipping source",
            source_id=source_id,
            verbosity=verbosity,
            details=_with_attempt({**stats, "doc_type": doc_type}, attempt, max_attempts),
            accepted=False,
        )
        return False

    scrape_config_fingerprint = _sha256_hex(json.dumps(final_scrape_config, sort_keys=True, default=str))
    content_hash = _sha256_hex(combined_text)
    hash_parts = [content_hash]
    if config_fingerprint is not None:
        hash_parts.append(config_fingerprint)
    hash_parts.append(scrape_config_fingerprint)
    if doc_type:
        hash_parts.append(doc_type)
    effective_hash = _sha256_hex(":".join(hash_parts))

    await send_ingest_event(
        client,
        callback_url,
        job_id=job_id,
        phase="sources",
        event_type="source.fetch_completed",
        stage="processing",
        severity="info",
        message=f"{attempt_prefix}fetch completed: kept {stats['pages_kept']}/{stats['pages_fetched']} pages",
        source_id=source_id,
        verbosity=verbosity,
        details=_with_attempt(
            {
                **stats,
                "content_hash": content_hash,
                "effective_hash": effective_hash,
                "scrape_config_fingerprint": scrape_config_fingerprint,
                "strategy": strategy_used,
                "start_url": final_scrape_config.get("start_url"),
                "doc_type": doc_type,
            },
            attempt,
            max_attempts,
        ),
    )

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
                    "scrape_config_fingerprint": scrape_config_fingerprint,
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
        doc_type=doc_type,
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

    chunks = _chunk_text(combined_text, chunk_tokens, chunk_overlap)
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
                "scrape_config_fingerprint": scrape_config_fingerprint,
                "strategy": strategy_used,
                "labeler_model": labeler_model,
                "pages_kept": stats.get("pages_kept"),
                "doc_type": doc_type,
            },
            attempt,
            max_attempts,
        ),
    )
    return True


async def probe_web_effective_hash(
    *,
    source: dict[str, Any],
    config_fingerprint: str,
    client: httpx.AsyncClient,
    doc_type: str | None,
) -> str | None:
    """Best-effort hash probe to support fast-path skip checks."""
    try:
        scraping_cfg = _build_scraping_runtime_config(source)
        text, _, final_scrape_config, _ = await _scrape_in_thread(scraping_cfg)
    except Exception:
        return None
    if not text:
        return None
    content_hash = _sha256_hex(text)
    scrape_config_fingerprint = _sha256_hex(json.dumps(final_scrape_config, sort_keys=True, default=str))
    hash_parts = [content_hash, config_fingerprint, scrape_config_fingerprint]
    if doc_type:
        hash_parts.append(doc_type)
    return _sha256_hex(":".join(hash_parts))
