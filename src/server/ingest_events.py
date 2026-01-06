from datetime import datetime, timezone
import asyncio
import sys
from typing import Any, Optional
from uuid import uuid4
from zoneinfo import ZoneInfo

import httpx

SCHEMA_VERSION = "1.0"

# Best-effort per-job sequence counter to order events.
_SEQ_MAP: dict[str, int] = {}


def _next_seq(job_id: str) -> int:
    current = _SEQ_MAP.get(job_id, 0) + 1
    _SEQ_MAP[job_id] = current
    return current


def _ts() -> str:
    try:
        tz = ZoneInfo("Europe/Rome")
    except Exception:
        tz = timezone.utc
    now = datetime.now(tz)
    return f"{now.strftime('%Y-%m-%d_%H:%M:%S')}-{now.microsecond // 1000:03d}"


async def send_ingest_event(
    client: httpx.AsyncClient,
    callback_url: str,
    *,
    job_id: str,
    phase: str,
    event_type: str,
    message: str,
    source_id: Optional[str] = None,
    stage: str = "processing",
    severity: str = "info",
    verbosity: str = "normal",
    details: Optional[dict[str, Any]] = None,
    accepted: bool = True,
    max_attempts: int = 3,
    backoff_seconds: float = 0.2,
) -> None:
    """Emit a webhook event with a stable envelope for ingest flows."""
    payload = {
        "schema_version": SCHEMA_VERSION,
        "event_id": uuid4().hex,
        "seq": _next_seq(job_id),
        "job_id": job_id,
        "source_id": source_id,
        "phase": phase,
        "stage": stage.lower(),
        "severity": severity.lower(),
        "verbosity": verbosity,
        "timestamp": _ts(),
        "accepted": accepted,
        "message": message,
        "type": event_type,
        "details": details or {},
    }
    attempts = max(1, max_attempts)
    backoff = max(0.0, backoff_seconds)
    for attempt in range(1, attempts + 1):
        try:
            resp = await client.post(callback_url, json=payload)
            if resp.status_code >= 400:
                body = ""
                try:
                    body = resp.text
                except Exception:
                    body = "<unavailable>"
                sys.stderr.write(
                    f"[ingest-event] webhook rejected event (status={resp.status_code}) "
                    f"job_id={job_id} source_id={source_id} type={event_type} "
                    f"url={callback_url} body={body} payload={payload}\n"
                )
            return
        except Exception as exc:
            if attempt >= attempts:
                sys.stderr.write(
                    f"[ingest-event] failed to deliver event after {attempts} attempts "
                    f"(job_id={job_id}, source_id={source_id}, type={event_type}, url={callback_url}): {exc}\n"
                )
                return
            await asyncio.sleep(backoff * attempt)
