import asyncio
import json
from datetime import datetime
from typing import Optional, Protocol

import redis.asyncio as redis

from .schemas import IngestStatusResponse


class JobStore(Protocol):
    """Strategy interface for ingest job persistence."""

    async def create_job(self, status: IngestStatusResponse) -> None: ...

    async def update_job(self, status: IngestStatusResponse) -> None: ...

    async def get_job(self, job_id: str) -> Optional[IngestStatusResponse]: ...


class InMemoryJobStore(JobStore):
    """Simple in-process storage for development."""

    def __init__(self) -> None:
        self._jobs: dict[str, IngestStatusResponse] = {}

    async def create_job(self, status: IngestStatusResponse) -> None:
        self._jobs[status.job_id] = status

    async def update_job(self, status: IngestStatusResponse) -> None:
        self._jobs[status.job_id] = status

    async def get_job(self, job_id: str) -> Optional[IngestStatusResponse]:
        return self._jobs.get(job_id)


class RedisJobStore(JobStore):
    """Redis-backed storage for sharing state across processes."""

    def __init__(self, url: str, prefix: str = "ingest:job") -> None:
        self.client = redis.from_url(
            url,
            decode_responses=True,
            socket_timeout=2.0,
            socket_connect_timeout=2.0,
            retry_on_timeout=False,
        )
        self.prefix = prefix.rstrip(":")
        self.timeout = 2.0

    def _key(self, job_id: str) -> str:
        return f"{self.prefix}:{job_id}"

    async def _ensure_available(self) -> None:
        """Short health check so requests fail fast when Redis is unavailable."""
        try:
            await asyncio.wait_for(self.client.ping(), timeout=min(self.timeout, 0.5))
        except Exception as exc:
            raise ConnectionError("redis job backend unavailable") from exc

    async def create_job(self, status: IngestStatusResponse) -> None:
        await self._write(status)

    async def update_job(self, status: IngestStatusResponse) -> None:
        await self._write(status)

    async def get_job(self, job_id: str) -> Optional[IngestStatusResponse]:
        await self._ensure_available()
        key = self._key(job_id)
        data = await asyncio.wait_for(self.client.get(key), timeout=self.timeout)
        if data is None:
            return None
        return self._decode(data)

    async def _write(self, status: IngestStatusResponse) -> None:
        await self._ensure_available()
        key = self._key(status.job_id)
        payload = self._encode(status)
        await asyncio.wait_for(self.client.set(key, payload), timeout=self.timeout)

    def _encode(self, status: IngestStatusResponse) -> str:
        # model_dump in JSON mode to serialize datetimes as strings
        data = status.model_dump(mode="json")
        return json.dumps(data)

    def _decode(self, payload: bytes | str) -> IngestStatusResponse:
        raw = json.loads(payload)
        # Restore datetimes
        for ts_field in ("created_at", "updated_at"):
            if raw.get(ts_field):
                raw[ts_field] = datetime.fromisoformat(raw[ts_field])
        for source in raw.get("sources", []) or []:
            if source.get("updated_at"):
                source["updated_at"] = datetime.fromisoformat(source["updated_at"])
        return IngestStatusResponse(**raw)
