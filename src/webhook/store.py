from __future__ import annotations

import asyncio
import json
import os
import time
from collections import defaultdict
from typing import Any, AsyncIterator, Protocol, runtime_checkable

try:  # Optional Redis import at module load; Redis store will guard on None.
    import redis.asyncio as redis  # type: ignore
    from redis.asyncio import Redis
except ImportError:  # pragma: no cover
    redis = None  # type: ignore
    Redis = None  # type: ignore


@runtime_checkable
class EventStore(Protocol):
    async def add_event(self, job_id: str, payload: dict[str, Any]) -> None: ...

    async def history(self, job_id: str) -> list[dict[str, Any]]: ...

    def stream(self, job_id: str) -> AsyncIterator[dict[str, Any]]: ...

    async def recent_jobs(self, limit: int = 20) -> list[dict[str, Any]]: ...

    async def reset_all(self) -> None: ...


class InMemoryEventStore(EventStore):
    """In-memory buffer plus per-job queues for streaming webhook events."""

    def __init__(self) -> None:
        self._buffers: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._queues: dict[str, asyncio.Queue[dict[str, Any]]] = defaultdict(asyncio.Queue)
        self._lock = asyncio.Lock()
        self._recent: list[str] = []
        self._created: dict[str, str] = {}

    async def add_event(self, job_id: str, payload: dict[str, Any]) -> None:
        async with self._lock:
            self._buffers[job_id].append(payload)
            queue = self._queues[job_id]
            queue.put_nowait(payload)
            created_at = payload.get("timestamp") or time.strftime("%Y-%m-%d_%H:%M:%S", time.gmtime())
            self._created.setdefault(job_id, created_at)
            self._recent.append(job_id)
            if len(self._recent) > 200:
                self._recent = self._recent[-200:]

    async def history(self, job_id: str) -> list[dict[str, Any]]:
        async with self._lock:
            return list(self._buffers.get(job_id, []))

    def stream(self, job_id: str) -> AsyncIterator[dict[str, Any]]:
        return self._stream(job_id)

    async def _stream(self, job_id: str) -> AsyncIterator[dict[str, Any]]:
        for item in await self.history(job_id):
            yield item
        queue = await self._get_queue(job_id)
        while True:
            item = await queue.get()
            yield item

    async def _get_queue(self, job_id: str) -> asyncio.Queue[dict[str, Any]]:
        async with self._lock:
            return self._queues[job_id]

    async def recent_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        async with self._lock:
            seen: set[str] = set()
            ordered: list[dict[str, Any]] = []
            for jid in reversed(self._recent):
                if jid in seen:
                    continue
                seen.add(jid)
                ordered.append({"job_id": jid, "created_at": self._created.get(jid)})
                if len(ordered) >= limit:
                    break
            return ordered

    async def reset_all(self) -> None:
        async with self._lock:
            self._buffers.clear()
            self._queues.clear()
            self._recent.clear()
            self._created.clear()


class RedisEventStore(EventStore):
    """Redis-backed store using lists for history and pubsub for streaming."""

    def __init__(self, url: str, channel_prefix: str = "job-events") -> None:
        if redis is None or Redis is None:
            raise RuntimeError("redis extra not installed")
        # use type: ignore to silence type checker when Redis is unavailable at analysis time
        self._redis: Redis = redis.from_url(url)  # type: ignore[assignment]
        self._channel_prefix = channel_prefix
        self._recent_key = f"{self._channel_prefix}:recent"
        self._created_key = f"{self._channel_prefix}:created_at"

    def _list_key(self, job_id: str) -> str:
        return f"{self._channel_prefix}:history:{job_id}"

    def _channel(self, job_id: str) -> str:
        return f"{self._channel_prefix}:{job_id}"

    async def add_event(self, job_id: str, payload: dict[str, Any]) -> None:
        data = json.dumps(payload)
        await self._redis.rpush(self._list_key(job_id), data)  # type: ignore[func-returns-value]
        await self._redis.publish(self._channel(job_id), data)  # type: ignore[func-returns-value]
        try:
            created_at = payload.get("timestamp") or time.strftime("%Y-%m-%d_%H:%M:%S", time.gmtime())
            exists = await self._redis.hexists(self._created_key, job_id)  # type: ignore[func-returns-value]
            if not exists:
                await self._redis.hset(self._created_key, job_id, created_at)  # type: ignore[func-returns-value]
            await self._redis.zadd(self._recent_key, {job_id: time.time()})  # type: ignore[func-returns-value]
            await self._redis.zremrangebyrank(self._recent_key, 0, -201)  # keep latest 200
        except Exception:
            pass

    async def history(self, job_id: str) -> list[dict[str, Any]]:
        raw_items = await self._redis.lrange(  # type: ignore[func-returns-value]
            self._list_key(job_id), 0, -1
        )
        return [json.loads(item) for item in raw_items]

    def stream(self, job_id: str) -> AsyncIterator[dict[str, Any]]:
        return self._stream(job_id)

    async def _stream(self, job_id: str) -> AsyncIterator[dict[str, Any]]:
        for item in await self.history(job_id):
            yield item
        pubsub = self._redis.pubsub()
        await pubsub.subscribe(self._channel(job_id))  # type: ignore[func-returns-value]
        try:
            async for message in pubsub.listen():
                if message.get("type") != "message":
                    continue
                data = message.get("data")
                if not data:
                    continue
                try:
                    yield json.loads(data)
                except Exception:
                    continue
        finally:
            try:
                await pubsub.unsubscribe(self._channel(job_id))  # type: ignore[func-returns-value]
            finally:
                await pubsub.close()

    async def recent_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        try:
            items = await self._redis.zrevrange(self._recent_key, 0, limit - 1, withscores=True)  # type: ignore[func-returns-value]
            jobs: list[dict[str, Any]] = []
            for raw_jid, score in items:
                jid = raw_jid.decode() if isinstance(raw_jid, (bytes, bytearray)) else raw_jid
                created = None
                try:
                    created = await self._redis.hget(self._created_key, jid)  # type: ignore[func-returns-value]
                    if isinstance(created, (bytes, bytearray)):
                        created = created.decode()
                except Exception:
                    created = None
                if not created and score is not None:
                    created = time.strftime("%Y-%m-%d_%H:%M:%S", time.gmtime(float(score)))
                jobs.append({"job_id": jid, "created_at": created})
            return jobs
        except Exception:
            return []

    async def reset_all(self) -> None:
        try:
            keys: list[str] = []
            # collect history keys
            cursor: str | int = "0"
            pattern = f"{self._channel_prefix}:history:*"
            while True:
                cursor, batch = await self._redis.scan(cursor=cursor, match=pattern, count=100)  # type: ignore[func-returns-value]
                keys.extend(batch)
                if str(cursor) == "0":
                    break
            keys.append(self._recent_key)
            keys.append(self._created_key)
            if keys:
                await self._redis.delete(*keys)  # type: ignore[func-returns-value]
        except Exception:
            return


def _build_store() -> EventStore:
    backend = os.getenv("WEBHOOK_STORE_BACKEND", "memory").lower()
    if backend == "redis":
        url = os.getenv("REDIS_URL", "redis://redis:6379/0")
        try:
            return RedisEventStore(url=url)
        except Exception:
            # Fall back to in-memory if Redis is unavailable or not installed.
            return InMemoryEventStore()
    return InMemoryEventStore()


_STORE: EventStore = _build_store()


def get_store() -> EventStore:
    return _STORE
