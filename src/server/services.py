import asyncio
from typing import Any, Optional

import httpx
import redis.asyncio as redis
from fastapi import UploadFile

from .config import AppConfig
from .hash_registry import FsHashRegistry, HashRegistry, RedisHashRegistry
from .sources_service import SourcesService
from .metadata_service import MetadataService
from .metadata_store import FsMetadataStore, MetadataStore, RedisMetadataStore
from .query_service import QueryService
from .schemas import (
    IngestRequest,
    IngestResponse,
    MetadataResponse,
    MetadataTopicsResponse,
    QueryResponse,
)
from .source_registry import FsSourceRegistry, RedisSourceRegistry, SourceRegistry
from .vector_store import list_collections


class ServerService:
    """Business logic layer composed of smaller services."""

    def __init__(self, config: Optional[dict[str, Any]] = None, app_config: Optional[AppConfig] = None) -> None:
        self.cfg = app_config or AppConfig(config=config)
        self.metadata_store = self._create_metadata_store()
        self.hash_registry = self._create_hash_registry()
        self.source_registry = self._create_source_registry()
        self.sources_service = SourcesService(
            self.cfg,
            metadata_store=self.metadata_store,
            hash_registry=self.hash_registry,
        )
        self.query_service = QueryService()
        self.metadata_service = MetadataService(self.cfg, self.metadata_store, self.hash_registry, self.source_registry)

    async def metadata_ingest(self, req: IngestRequest) -> IngestResponse:
        return await self.sources_service.metadata_ingest(req)

    async def sources_ingest(self, req: IngestRequest) -> IngestResponse:
        return await self.sources_service.sources_ingest(req)

    async def query(
        self,
        query: str,
        callback_url: Optional[str] = None,
        image: Optional[UploadFile] = None,
    ) -> QueryResponse:
        return await self.query_service.query(query=query, callback_url=callback_url, image=image)

    async def get_ingest_status(self, job_id: str):
        return await self.sources_service.get_status(job_id)

    async def get_metadata(self, topic: str) -> MetadataResponse:
        return await self.metadata_service.get_metadata(topic)

    def _create_metadata_store(self) -> MetadataStore:
        backend = self.cfg.metadata_store_backend
        if backend == "redis" and self.cfg.redis_url:
            return RedisMetadataStore(url=self.cfg.redis_url)
        return FsMetadataStore(self.cfg.metadata_root)

    def _create_hash_registry(self) -> HashRegistry:
        backend = self.cfg.metadata_store_backend
        if backend == "redis" and self.cfg.redis_url:
            return RedisHashRegistry(url=self.cfg.redis_url)
        return FsHashRegistry(self.cfg.metadata_root)

    def _create_source_registry(self) -> SourceRegistry:
        backend = self.cfg.metadata_store_backend
        if backend == "redis" and self.cfg.redis_url:
            return RedisSourceRegistry(url=self.cfg.redis_url)
        return FsSourceRegistry(self.cfg.metadata_root)

    async def reset_metadata_topic(self, topic: str) -> None:
        await self.metadata_service.reset_topic(topic)

    async def reset_metadata_all(self) -> None:
        await self.metadata_service.reset_all()

    async def list_metadata(self) -> MetadataTopicsResponse:
        return await self.metadata_service.list_metadata()

    async def reset_redis_backend(self) -> None:
        if not self.cfg.redis_url:
            raise ConnectionError("redis url not configured")
        client = redis.from_url(
            self.cfg.redis_url,
            decode_responses=True,
            socket_timeout=2.0,
            socket_connect_timeout=2.0,
            retry_on_timeout=False,
        )
        try:
            await asyncio.wait_for(client.ping(), timeout=1.0)
            await asyncio.wait_for(client.flushdb(), timeout=2.0)
        except Exception as exc:
            raise ConnectionError(f"redis reset failed: {exc}") from exc
        finally:
            try:
                await client.close()
            except Exception:
                pass

    async def list_qdrant_collections(self) -> list[str]:
        async with httpx.AsyncClient(timeout=5.0) as client:
            try:
                return await list_collections(client, self.cfg.qdrant_url)
            except Exception as exc:
                raise ConnectionError(f"qdrant list failed: {exc}") from exc

    async def reset_qdrant_backend(self) -> list[str]:
        """Drop all Qdrant collections (best-effort) and clear per-source hashes."""
        async with httpx.AsyncClient(timeout=5.0) as client:
            try:
                resp = await client.get(f"{self.cfg.qdrant_url}/collections")
                resp.raise_for_status()
                payload = resp.json() or {}
                collections = [c.get("name") for c in payload.get("result", {}).get("collections", []) if c.get("name")]
            except Exception as exc:
                raise ConnectionError(f"qdrant reset failed during listing: {exc}") from exc

            deleted: list[str] = []
            for name in collections:
                try:
                    del_resp = await client.delete(f"{self.cfg.qdrant_url}/collections/{name}")
                    del_resp.raise_for_status()
                    deleted.append(name)
                except Exception as exc:
                    raise ConnectionError(f"qdrant reset failed deleting collection '{name}': {exc}") from exc
            try:
                await self.source_registry.reset_all()
            except Exception:
                # Non-fatal: collection reset already performed
                pass
            return deleted

    async def delete_qdrant_collection(self, collection: str, topic: str) -> bool:
        """Drop a single Qdrant collection and clear per-source hashes for the given topic."""
        async with httpx.AsyncClient(timeout=5.0) as client:
            try:
                del_resp = await client.delete(f"{self.cfg.qdrant_url}/collections/{collection}")
                if del_resp.status_code not in (200, 204, 404):
                    del_resp.raise_for_status()
            except Exception as exc:
                raise ConnectionError(f"qdrant delete failed for '{collection}': {exc}") from exc
        try:
            await self.source_registry.reset_topic(topic)
        except Exception:
            # best-effort; collection already deleted
            pass
        return True


def get_service() -> ServerService:
    """FastAPI dependency that provides the service layer."""
    return ServerService()
