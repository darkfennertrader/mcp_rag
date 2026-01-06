import asyncio
from pathlib import Path
from typing import Optional, Protocol

import redis.asyncio as redis


class HashRegistry(Protocol):
    async def write_hash(self, topic: str, value: str) -> None: ...

    async def read_hash(self, topic: str) -> Optional[str]: ...

    async def delete_hash(self, topic: str) -> None: ...

    async def reset_all(self) -> None: ...


class FsHashRegistry(HashRegistry):
    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, topic: str) -> Path:
        return self.root / "topics" / topic / "metadata.hash"

    async def write_hash(self, topic: str, value: str) -> None:
        path = self._path(topic)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value, encoding="utf-8")

    async def read_hash(self, topic: str) -> Optional[str]:
        path = self._path(topic)
        if not path.exists():
            return None
        return path.read_text(encoding="utf-8").strip()

    async def delete_hash(self, topic: str) -> None:
        path = self._path(topic)
        if path.exists():
            path.unlink()

    async def reset_all(self) -> None:
        topics_dir = self.root / "topics"
        if not topics_dir.exists():
            return
        for hash_file in topics_dir.rglob("metadata.hash"):
            try:
                hash_file.unlink()
            except Exception:
                continue


class RedisHashRegistry(HashRegistry):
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
        return f"{self.prefix}:{topic}:hash"

    async def _run(self, coro, timeout: float | None = None):
        """Guard Redis calls with an asyncio timeout to avoid hanging the API."""
        return await asyncio.wait_for(coro, timeout or self.timeout)

    async def _ensure_available(self) -> None:
        """Short health check so requests fail fast when Redis is unavailable."""
        try:
            await self._run(self.client.ping(), timeout=min(self.timeout, 0.5))
        except Exception as exc:
            raise ConnectionError("redis hash backend unavailable") from exc

    async def write_hash(self, topic: str, value: str) -> None:
        await self._ensure_available()
        await self._run(self.client.set(self._key(topic), value))

    async def read_hash(self, topic: str) -> Optional[str]:
        await self._ensure_available()
        return await self._run(self.client.get(self._key(topic)))

    async def delete_hash(self, topic: str) -> None:
        await self._ensure_available()
        await self._run(self.client.delete(self._key(topic)))

    async def reset_all(self) -> None:
        try:
            await self._ensure_available()
        except Exception:
            return
        cursor: str | int = "0"
        pattern = f"{self.prefix}:*:hash"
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
