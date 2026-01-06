from datetime import datetime, timezone
from typing import Any

import httpx

from .hash_registry import HashRegistry
from .ingest_events import send_ingest_event
from .job_store import JobStore
from .metadata_store import MetadataStore


async def persist_metadata(
    *,
    topic: str,
    job_id: str,
    metadata_payload: dict[str, Any],
    metadata_hash: str,
    metadata_store: MetadataStore,
    hash_registry: HashRegistry,
    store: JobStore,
    client: httpx.AsyncClient,
    callback_url: str,
    metadata_weight: float,
    verbosity: str,
) -> None:
    """Write metadata + hash and emit status/event updates."""
    await metadata_store.write_metadata(topic=topic, metadata=metadata_payload)
    await hash_registry.write_hash(topic=topic, value=metadata_hash)

    job = await store.get_job(job_id)
    if job:
        job.status = "processing"
        job.progress = metadata_weight
        now = datetime.now(timezone.utc)
        job.updated_at = now
        if job.sources:
            job.sources[0].status = "succeeded"
            job.sources[0].message = "metadata persisted"
            job.sources[0].progress = metadata_weight
            job.sources[0].updated_at = now
        await store.update_job(job)

    await send_ingest_event(
        client,
        callback_url,
        job_id=job_id,
        phase="metadata",
        event_type="metadata.persisted",
        stage="processing",
        message="metadata persisted",
        source_id="metadata",
        verbosity=verbosity,
        details={"metadata_hash": metadata_hash},
    )
