from __future__ import annotations

import json
from typing import Any

from fastapi import Depends, FastAPI
from fastapi.responses import StreamingResponse

from .schemas import WebhookEvent
from .store import EventStore, get_store


def _format_sse(data: dict[str, Any]) -> str:
    return f"data: {json.dumps(data)}\n\n"


async def _sse_stream(job_id: str, store: EventStore):
    async for event in store.stream(job_id):
        yield _format_sse(event)


def create_app() -> FastAPI:
    app = FastAPI(title="MCP Webhook Sidecar")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/webhook")
    async def handle_webhook(
        payload: WebhookEvent, store: EventStore = Depends(get_store)
    ) -> dict[str, str]:
        await store.add_event(payload.job_id, payload.model_dump())
        return {"status": "accepted", "job_id": payload.job_id}

    @app.get("/jobs/recent")
    async def recent_jobs(store: EventStore = Depends(get_store)) -> dict[str, Any]:
        jobs = await store.recent_jobs(limit=20)
        return {"jobs": jobs}

    @app.delete("/reset")
    async def reset_events(store: EventStore = Depends(get_store)) -> dict[str, str]:
        await store.reset_all()
        return {"status": "ok"}

    @app.get("/jobs/{job_id}")
    async def job_events(job_id: str, store: EventStore = Depends(get_store)) -> dict[str, Any]:
        events = await store.history(job_id)
        return {"job_id": job_id, "events": events}

    @app.get("/events/{job_id}")
    async def stream_events(
        job_id: str, store: EventStore = Depends(get_store)
    ) -> StreamingResponse:
        return StreamingResponse(_sse_stream(job_id, store), media_type="text/event-stream")

    return app


app = create_app()
