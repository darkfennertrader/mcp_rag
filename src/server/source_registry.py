import asyncio
import json
from pathlib import Path
from typing import Dict, Protocol

import redis.asyncio as redis


class SourceRegistry(Protocol):
    async def read_source_hashes(self, topic: str) -> Dict[str, str]: ...

    async def write_source_hash(self, topic: str, source_id: str, value: str) -> None: ...

    async def delete_source(self, topic: str, source_id: str) -> None: ...

    async def reset_topic(self, topic: str) -> None: ...

    async def reset_all(self) -> None: ...


class FsSourceRegistry(SourceRegistry):
    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, topic: str) -> Path:
        return self.root / "topics" / topic / "sources.hash.json"

    async def read_source_hashes(self, topic: str) -> Dict[str, str]:
        path = self._path(topic)
        if not path.exists():
            return {}
        with path.open("r", encoding="utf-8") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                return {}
        if not isinstance(data, dict):
            return {}
        return {k: str(v) for k, v in data.items()}

    async def write_source_hash(self, topic: str, source_id: str, value: str) -> None:
        path = self._path(topic)
        path.parent.mkdir(parents=True, exist_ok=True)
        current = await self.read_source_hashes(topic)
        current[source_id] = value
        with path.open("w", encoding="utf-8") as f:
            json.dump(current, f, indent=2)

    async def delete_source(self, topic: str, source_id: str) -> None:
        path = self._path(topic)
        if not path.exists():
            return
        current = await self.read_source_hashes(topic)
        if source_id in current:
            current.pop(source_id, None)
            with path.open("w", encoding="utf-8") as f:
                json.dump(current, f, indent=2)

    async def reset_topic(self, topic: str) -> None:
        path = self._path(topic)
        if path.exists():
            path.unlink()

    async def reset_all(self) -> None:
        topics_dir = self.root / "topics"
        if not topics_dir.exists():
            return
        for file in topics_dir.rglob("sources.hash.json"):
            try:
                file.unlink()
            except Exception:
                continue


class RedisSourceRegistry(SourceRegistry):
    def __init__(self, url: str, prefix: str = "metadata", timeout: float = 2.0) -> None:
        self.client = redis.from_url(
            url,
            decode_responses=True,
            socket_timeout=timeout,
            socket_connect_timeout=timeout,
            retry_on_timeout=False,
        )
        self.prefix = prefix.rstrip(":")
        self.timeout = timeout

    def _key(self, topic: str) -> str:
        return f"{self.prefix}:{topic}:sources"

    async def _run(self, coro, timeout: float | None = None):
        return await asyncio.wait_for(coro, timeout or self.timeout)

    async def _ensure_available(self) -> None:
        try:
            await self._run(self.client.ping(), timeout=min(self.timeout, 0.5))
        except Exception as exc:
            raise ConnectionError("redis source registry unavailable") from exc

    async def read_source_hashes(self, topic: str) -> Dict[str, str]:
        await self._ensure_available()
        raw = await self._run(self.client.hgetall(self._key(topic)))
        return {k: str(v) for k, v in (raw or {}).items()}

    async def write_source_hash(self, topic: str, source_id: str, value: str) -> None:
        await self._ensure_available()
        await self._run(self.client.hset(self._key(topic), source_id, value))

    async def delete_source(self, topic: str, source_id: str) -> None:
        await self._ensure_available()
        await self._run(self.client.hdel(self._key(topic), source_id))

    async def reset_topic(self, topic: str) -> None:
        await self._ensure_available()
        await self._run(self.client.delete(self._key(topic)))

    async def reset_all(self) -> None:
        try:
            await self._ensure_available()
        except Exception:
            return
        cursor: str | int = "0"
        pattern = f"{self.prefix}:*:sources"
        keys: list[str] = []
        while True:
            try:
                cursor, batch = await self._run(self.client.scan(cursor=cursor, match=pattern, count=100), timeout=1.0)
            except Exception:
                break
            keys.extend(batch)
            if str(cursor) == "0":
                break
        if keys:
            try:
                await self._run(self.client.delete(*keys), timeout=1.0)
            except Exception:
                pass
