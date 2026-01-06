import asyncio
import json
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

try:
    import trafilatura  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    trafilatura = None  # type: ignore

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


DEFAULT_CONTENT_SELECTORS = ["#mainbody", "main", "article", "#main", ".content", "body"]
DEFAULT_STRIP_SELECTORS = [
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    "script",
    "style",
    "noscript",
    ".sidebar",
    ".ads",
    ".ad",
    ".cookie-banner",
    ".cookie",
    ".social-share",
]


@dataclass
class CrawlConfig:
    crawl_depth: int = 0
    same_domain_only: bool = True
    same_path_prefix_only: bool = True
    follow_url_patterns: list[re.Pattern[str]] = None  # type: ignore[assignment]
    max_pages: int = 10


@dataclass
class ScrapeConfig:
    content_selectors: list[str]
    strip_selectors: list[str]
    max_chars: int
    min_chars: int


def _build_crawl_config(source: dict[str, Any]) -> CrawlConfig:
    crawling = source.get("crawling") or {}
    patterns = []
    for pat in crawling.get("follow_url_patterns") or []:
        try:
            patterns.append(re.compile(pat))
        except re.error:
            continue
    return CrawlConfig(
        crawl_depth=int(crawling.get("crawl_depth") or 0),
        same_domain_only=bool(crawling.get("same_domain_only", True)),
        same_path_prefix_only=bool(crawling.get("same_path_prefix_only", True)),
        follow_url_patterns=patterns,
        max_pages=int(crawling.get("max_pages") or 10),
    )


def _build_scrape_config(source: dict[str, Any]) -> ScrapeConfig:
    scraping = source.get("scraping") or {}
    selectors = scraping.get("content_selector") or []
    strip_selectors = scraping.get("strip_selectors") or []
    max_chars = int(scraping.get("max_chars") or 20000)
    min_chars = int(scraping.get("min_chars") or 300)
    return ScrapeConfig(
        content_selectors=[s for s in selectors if s] or DEFAULT_CONTENT_SELECTORS,
        strip_selectors=[s for s in strip_selectors if s] or DEFAULT_STRIP_SELECTORS,
        max_chars=max_chars,
        min_chars=min_chars,
    )


def _normalize_href(base: str, href: str | None) -> str | None:
    if not href:
        return None
    href = href.strip()
    if href.startswith("#") or href.startswith("mailto:") or href.startswith("javascript:"):
        return None
    joined = urljoin(base, href)
    parsed = urlparse(joined)
    if parsed.scheme not in ("http", "https"):
        return None
    return parsed.geturl()


def _should_follow(base_parsed, target_parsed, cfg: CrawlConfig, follow_patterns: list[re.Pattern[str]]) -> bool:
    if cfg.same_domain_only and target_parsed.netloc != base_parsed.netloc:
        return False
    if cfg.same_path_prefix_only and not target_parsed.path.startswith(base_parsed.path):
        return False
    if follow_patterns:
        return any(p.search(target_parsed.geturl()) for p in follow_patterns)
    return True


def _clean_html(html: str, scrape_cfg: ScrapeConfig) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for selector in scrape_cfg.strip_selectors:
        for node in soup.select(selector):
            node.decompose()
    candidates = []
    for selector in scrape_cfg.content_selectors:
        candidates.extend(soup.select(selector))
    if not candidates:
        candidates = [soup.body] if soup.body else []
    texts: list[str] = []
    for node in candidates:
        if not node:
            continue
        text = node.get_text(" ", strip=True)
        if not text:
            continue
        texts.append(text)
    combined = "\n\n".join(texts)
    combined = re.sub(r"\s+", " ", combined).strip()
    if len(combined) > scrape_cfg.max_chars:
        combined = combined[: scrape_cfg.max_chars]
    if not combined:
        # Fallback: basic body text without selectors, scripts/styles already stripped.
        body = soup.body or soup
        combined = re.sub(r"\s+", " ", body.get_text(" ", strip=True)).strip()
    return combined


def _extract_text(html: str, scrape_cfg: ScrapeConfig, url: str | None) -> str:
    """Prefer trafilatura for main content; fall back to selector-based extraction."""
    text = ""
    if trafilatura is not None:
        try:
            extracted = trafilatura.extract(  # type: ignore[attr-defined]
                html,
                url=url,
                include_comments=False,
                output_format="text",
            )
            if extracted:
                text = extracted.strip()
        except Exception:
            text = ""
    if not text:
        text = _clean_html(html, scrape_cfg)
    if not text:
        # Fallback to meta/JSON-LD descriptions for sites that hide main content.
        try:
            soup = BeautifulSoup(html, "html.parser")
            metas: list[str] = []
            for attr in ("description", "og:description", "twitter:description"):
                tag = soup.find("meta", attrs={"name": attr}) or soup.find("meta", attrs={"property": attr})
                if tag and tag.get("content"):
                    metas.append(str(tag["content"]).strip())
            if metas:
                text = "\n\n".join(metas).strip()
            if not text:
                for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
                    data_raw = script.string or script.get_text() or ""
                    try:
                        data = json.loads(data_raw)
                    except Exception:
                        continue
                    if isinstance(data, dict):
                        desc = data.get("description")
                        if isinstance(desc, str) and desc.strip():
                            text = desc.strip()
                            break
        except Exception:
            pass
    if len(text) > scrape_cfg.max_chars:
        text = text[: scrape_cfg.max_chars]
    return text


async def _crawl_and_extract(
    *,
    source: dict[str, Any],
    client: httpx.AsyncClient,
    attempt_prefix: str,
    source_id: str,
    verbosity: str,
    callback_url: str,
    job_id: str,
    attempt: int,
    max_attempts: int | None,
    emit_events: bool = True,
) -> tuple[str, dict[str, Any]]:
    crawl_cfg = _build_crawl_config(source)
    scrape_cfg = _build_scrape_config(source)
    start_url = source.get("uri")
    if not start_url:
        raise ValueError("website source missing required uri")

    base_parsed = urlparse(start_url)
    queue: deque[tuple[str, int]] = deque()
    queue.append((start_url, 0))
    visited: set[str] = set()
    kept_texts: list[str] = []
    pages_fetched = 0
    pages_kept = 0
    skipped_pages = 0
    fallback_texts: list[tuple[int, str, str]] = []
    follow_patterns = crawl_cfg.follow_url_patterns or []
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; BGGIngestBot/1.0; +https://github.com/)",
        "Accept-Language": "en-US,en;q=0.8",
    }

    while queue and pages_fetched < crawl_cfg.max_pages:
        url, depth = queue.popleft()
        if url in visited:
            continue
        visited.add(url)
        try:
            resp = await client.get(url, headers=headers)
            resp.raise_for_status()
            html = resp.text
        except Exception as exc:
            skipped_pages += 1
            if emit_events:
                await send_ingest_event(
                    client,
                    callback_url,
                    job_id=job_id,
                    phase="sources",
                    event_type="source.fetch_failed",
                    stage="processing",
                    severity="warn",
                    message=f"{attempt_prefix}page fetch failed: {url} ({exc})",
                    source_id=source_id,
                    verbosity=verbosity,
                    details=_with_attempt({"url": url, "depth": depth, "error": str(exc)}, attempt, max_attempts),
                    accepted=False,
                )
            continue

        pages_fetched += 1
        text = _extract_text(html, scrape_cfg, url)
        if len(text) < scrape_cfg.min_chars:
            skipped_pages += 1
            if text:
                fallback_texts.append((len(text), url, text))
        else:
            pages_kept += 1
            kept_texts.append(f"[URL: {url}]\n{text}")

        if depth < crawl_cfg.crawl_depth:
            soup = BeautifulSoup(html, "html.parser")
            for link in soup.find_all("a"):
                href = _normalize_href(url, link.get("href"))
                if not href or href in visited:
                    continue
                parsed = urlparse(href)
                if _should_follow(base_parsed, parsed, crawl_cfg, follow_patterns):
                    queue.append((href, depth + 1))

    if not kept_texts and fallback_texts:
        # Use the longest sub-threshold page to avoid hard-failing on sparse pages.
        best_len, best_url, best_text = max(fallback_texts, key=lambda t: t[0])
        kept_texts.append(f"[URL: {best_url}]\n{best_text}")
        pages_kept = 1
        skipped_pages = max(0, skipped_pages - 1)

    combined_text = "\n\n".join(kept_texts).strip()
    stats = {
        "pages_fetched": pages_fetched,
        "pages_kept": pages_kept,
        "skipped_pages": skipped_pages,
        "total_chars": len(combined_text),
        "max_pages": crawl_cfg.max_pages,
    }
    return combined_text, stats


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
        details=_with_attempt({"uri": source.get("uri"), "doc_type": doc_type}, attempt, max_attempts),
    )
    await update_job_source(
        store,
        job_id,
        source_id,
        status="processing",
        message="fetching website",
        progress=metadata_weight + per_source_progress * progress_index,
    )

    combined_text, stats = await _crawl_and_extract(
        source=source,
        client=client,
        attempt_prefix=attempt_prefix,
        source_id=source_id,
        verbosity=verbosity,
        callback_url=callback_url,
        job_id=job_id,
        attempt=attempt,
        max_attempts=max_attempts,
        emit_events=True,
    )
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

    content_hash = _sha256_hex(combined_text)
    hash_parts = [content_hash]
    if config_fingerprint is not None:
        hash_parts.append(config_fingerprint)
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
    attempt_prefix = ""
    source_id = source.get("id") or "unknown"
    try:
        text, _ = await _crawl_and_extract(
        source=source,
        client=client,
        attempt_prefix=attempt_prefix,
        source_id=source_id,
        verbosity="quiet",
        callback_url="",  # not used for probe
        job_id="",
        attempt=1,
        max_attempts=None,
        emit_events=False,
    )
    except Exception:
        return None
    content_hash = _sha256_hex(text)
    return _sha256_hex(f"{content_hash}:{config_fingerprint}:{doc_type or ''}")
