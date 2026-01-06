from __future__ import annotations

import asyncio
import json
from typing import Any, Callable, Coroutine, Optional, TypeVar

import httpx

T = TypeVar("T")


def run_async(coro: Coroutine[Any, Any, T]) -> T:
    """Execute a coroutine even if an event loop is already running."""
    try:
        return asyncio.run(coro)
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            return loop.run_until_complete(coro)
        finally:
            asyncio.set_event_loop(None)
            loop.close()


async def post_request(
    api_base: str,
    path: str,
    *,
    json_body: Optional[dict[str, Any]] = None,
    data: Optional[dict[str, str]] = None,
    files: Optional[dict[str, Any]] = None,
    timeout: float,
) -> httpx.Response:
    async with httpx.AsyncClient(timeout=timeout) as client:
        return await client.post(f"{api_base}{path}", json=json_body, data=data, files=files)


async def ingest_request(
    api_base: str,
    source_uri: str,
    *,
    callback_url: Optional[str] = None,
    metadata: Optional[dict[str, Any]] = None,
    timeout: float = 15.0,
) -> httpx.Response:
    payload: dict[str, Any] = {"source_uri": source_uri}
    if callback_url:
        payload["callback_url"] = callback_url
    if metadata is not None:
        payload["metadata"] = metadata
    return await post_request(api_base, "/ingest", json_body=payload, timeout=timeout)


async def query_request(
    api_base: str,
    query_text: str,
    *,
    callback_url: Optional[str] = None,
    image: Optional[tuple[str, bytes, str]] = None,
    timeout: float = 30.0,
) -> httpx.Response:
    data: dict[str, str] = {"query": query_text}
    if callback_url:
        data["callback_url"] = callback_url
    files = {"image": image} if image is not None else None
    return await post_request(api_base, "/query", data=data, files=files, timeout=timeout)


async def corpus_meta_request(
    api_base: str,
    corpus_id: str,
    topics: list[str],
    *,
    metadata: Optional[dict[str, Any]] = None,
    timeout: float = 15.0,
) -> httpx.Response:
    payload: dict[str, Any] = {"corpus_id": corpus_id, "topics": topics}
    if metadata is not None:
        payload["metadata"] = metadata
    return await post_request(api_base, "/corpora/meta", json_body=payload, timeout=timeout)


async def stream_job_events(
    webhook_base: str, job_id: str, on_event: Callable[[dict[str, Any]], None]
) -> None:
    """Listen to SSE job events and forward to a callback."""
    url = f"{webhook_base.rstrip('/')}/events/{job_id}"
    async with httpx.AsyncClient(timeout=None) as client:
        async with client.stream("GET", url) as resp:
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                raw = line.removeprefix("data:").strip()
                try:
                    event = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                on_event(event)
                stage = (event.get("stage") or "").lower()
                if stage in {"completed", "failed", "terminated"}:
                    break
