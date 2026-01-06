import asyncio
import json
from pathlib import Path
from typing import Any, Optional, Protocol

import redis.asyncio as redis


class MetadataStore(Protocol):
    async def write_metadata(self, topic: str, metadata: dict[str, Any]) -> None: ...

    async def read_metadata(self, topic: str) -> dict[str, Any]: ...

    async def delete_metadata(self, topic: str) -> None: ...

    async def reset_all(self) -> None: ...

    async def list_topics(self) -> list[str]: ...


class FsMetadataStore(MetadataStore):
    def __init__(self, root: Path) -> None:
        self.root = root

    def _topic_dir(self, topic: str) -> Path:
        return self.root / "topics" / topic

    async def write_metadata(self, topic: str, metadata: dict[str, Any]) -> None:
        topic_dir = self._topic_dir(topic)
        topic_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = topic_dir / "metadata.json"
        with metadata_path.open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    async def read_metadata(self, topic: str) -> dict[str, Any]:
        metadata_path = self._topic_dir(topic) / "metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"metadata not found for topic: {topic}")
        with metadata_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    async def delete_metadata(self, topic: str) -> None:
        metadata_path = self._topic_dir(topic) / "metadata.json"
        if metadata_path.exists():
            metadata_path.unlink()

    async def reset_all(self) -> None:
        topics_dir = self.root / "topics"
        if not topics_dir.exists():
            return
        for metadata_file in topics_dir.rglob("metadata.json"):
            try:
                metadata_file.unlink()
            except Exception:
                continue

    async def list_topics(self) -> list[str]:
        topics_dir = self.root / "topics"
        if not topics_dir.exists():
            return []
        topics: list[str] = []
        for metadata_file in topics_dir.rglob("metadata.json"):
            topics.append(metadata_file.parent.name)
        return sorted(set(topics))


class RedisMetadataStore(MetadataStore):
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
        return f"{self.prefix}:{topic}:json"

    async def _run(self, coro, timeout: float | None = None):
        """Guard Redis calls with an asyncio timeout to avoid hanging the API."""
        return await asyncio.wait_for(coro, timeout or self.timeout)

    async def _ensure_available(self) -> None:
        """Short health check so requests fail fast when Redis is unavailable."""
        try:
            await self._run(self.client.ping(), timeout=min(self.timeout, 0.5))
        except Exception as exc:
            raise ConnectionError("redis metadata backend unavailable") from exc

    async def write_metadata(self, topic: str, metadata: dict[str, Any]) -> None:
        await self._ensure_available()
        await self._run(self.client.set(self._key(topic), json.dumps(metadata, separators=(",", ":"), sort_keys=True)))

    async def read_metadata(self, topic: str) -> dict[str, Any]:
        await self._ensure_available()
        raw = await self._run(self.client.get(self._key(topic)))
        if raw is None:
            raise FileNotFoundError(f"metadata not found for topic: {topic}")
        return json.loads(raw)

    async def delete_metadata(self, topic: str) -> None:
        await self._ensure_available()
        await self._run(self.client.delete(self._key(topic)))

    async def reset_all(self) -> None:
        try:
            await self._ensure_available()
        except Exception:
            return
        cursor: str | int = "0"
        pattern = f"{self.prefix}:*:json"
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

    async def list_topics(self) -> list[str]:
        try:
            await self._ensure_available()
        except Exception:
            return []
        cursor: str | int = "0"
        pattern = f"{self.prefix}:*:json"
        topics: list[str] = []
        try:
            while True:
                cursor, batch = await self._run(self.client.scan(cursor=cursor, match=pattern, count=100), timeout=1.0)
                for key in batch:
                    # expected format: prefix:topic:json
                    parts = key.split(":")
                    if len(parts) >= 3:
                        topics.append(parts[-2])
                if str(cursor) == "0":
                    break
        except Exception:
            return []
        return sorted(set(topics))
