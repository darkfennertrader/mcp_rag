from datetime import datetime
from typing import Any, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class IngestRequest(BaseModel):
    # Either a single source URI (legacy) or a structured config payload/path.
    source_uri: Optional[str] = None
    # Inline YAML/JSON config payload for ingestion (job + corpus + sources).
    config: Optional[dict[str, Any]] = None
    # Path to a YAML config file to load (relative or absolute).
    config_path: Optional[str] = None
    callback_url: Optional[str] = None
    metadata: Optional[dict[str, Any]] = None
    # Controls how chatty webhook events are: quiet | normal | verbose
    verbosity: Optional[str] = None


class IngestResponse(BaseModel):
    job_id: str
    accepted: bool = True
    message: Optional[str] = None


class IngestSourceState(BaseModel):
    source_id: Optional[str] = None
    status: Literal["accepted", "processing", "succeeded", "failed"]
    progress: float = 0.0
    message: Optional[str] = None
    errors: List[str] = Field(default_factory=list)
    updated_at: datetime


class IngestStatusResponse(BaseModel):
    job_id: str
    status: Literal["accepted", "processing", "succeeded", "failed"]
    progress: float = 0.0
    errors: List[str] = Field(default_factory=list)
    sources: List[IngestSourceState] = Field(default_factory=list)
    corpus_id: Optional[str] = None
    source_ids: List[str] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class QueryResponse(BaseModel):
    job_id: str
    accepted: bool = True


class MetadataResponse(BaseModel):
    topic: str
    metadata: dict[str, Any]
    metadata_hash: Optional[str] = None


class MetadataTopic(BaseModel):
    topic: str
    metadata_hash: Optional[str] = None


class MetadataTopicsResponse(BaseModel):
    topics: List[MetadataTopic]


class LabelSet(BaseModel):
    service: list[str] = Field(default_factory=list)
    domain: list[str] = Field(default_factory=list)
    family: list[str] = Field(default_factory=list)
    doc_type: list[Literal["pdf", "website", "repo"]] = Field(default_factory=list)
    version: list[str] = Field(default_factory=list)
    language: list[str] = Field(default_factory=list)

    @field_validator(
        "service",
        "domain",
        "family",
        "doc_type",
        "version",
        "language",
        mode="before",
    )
    @classmethod
    def _coerce_list(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, (str, int, float)):
            return [str(value).strip()] if str(value).strip() else []
        if isinstance(value, list):
            cleaned = [str(v).strip() for v in value if str(v).strip()]
            return cleaned
        return []
