from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class WebhookEvent(BaseModel):
    schema_version: str
    event_id: str
    seq: int
    job_id: str
    source_id: Optional[str] = None
    phase: Literal["metadata", "sources", "query", "admin"]
    stage: Literal["accepted", "processing", "completed", "failed", "terminated", "warning"]
    severity: Literal["info", "warn", "error"]
    verbosity: Literal["quiet", "normal", "verbose"]
    timestamp: str
    accepted: bool
    message: Optional[str] = None
    type: Optional[str] = None
    details: dict[str, Any] = Field(default_factory=dict)
