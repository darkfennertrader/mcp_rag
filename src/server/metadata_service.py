from __future__ import annotations

from .config import AppConfig
from .hash_registry import HashRegistry
from .metadata_store import MetadataStore
from .source_registry import SourceRegistry
from .schemas import MetadataResponse, MetadataTopic, MetadataTopicsResponse


class MetadataService:
    """Serve stored metadata snapshots and hashes."""

    def __init__(self, cfg: AppConfig, metadata_store: MetadataStore, hash_registry: HashRegistry, source_registry: SourceRegistry) -> None:
        self.cfg = cfg
        self.metadata_store = metadata_store
        self.hash_registry = hash_registry
        self.source_registry = source_registry

    async def get_metadata(self, topic: str) -> MetadataResponse:
        metadata = await self.metadata_store.read_metadata(topic)
        metadata_hash = await self.hash_registry.read_hash(topic)
        return MetadataResponse(topic=topic, metadata=metadata, metadata_hash=metadata_hash)

    async def reset_topic(self, topic: str) -> None:
        await self.metadata_store.delete_metadata(topic)
        await self.hash_registry.delete_hash(topic)
        await self.source_registry.reset_topic(topic)

    async def reset_all(self) -> None:
        await self.metadata_store.reset_all()
        await self.hash_registry.reset_all()
        await self.source_registry.reset_all()

    async def list_metadata(self) -> MetadataTopicsResponse:
        topics = await self.metadata_store.list_topics()
        result: list[MetadataTopic] = []
        for topic in topics:
            try:
                metadata_hash = await self.hash_registry.read_hash(topic)
            except Exception:
                metadata_hash = None
            result.append(MetadataTopic(topic=topic, metadata_hash=metadata_hash))
        return MetadataTopicsResponse(topics=result)
