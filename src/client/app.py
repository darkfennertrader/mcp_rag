from __future__ import annotations

import json
import os
from typing import Any, Optional

import httpx
import streamlit as st

from api_client import (
    corpus_meta_request,
    ingest_request,
    query_request,
    run_async,
    stream_job_events,
)


DEFAULT_API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000/api")
DEFAULT_WEBHOOK_BASE = os.getenv("WEBHOOK_BASE_URL", "http://localhost:8100")


def render_response(resp: httpx.Response) -> None:
    """Display status and content in a user-friendly way."""
    st.write(f"Status: {resp.status_code}")
    try:
        st.json(resp.json())
    except Exception:
        st.text(resp.text)


def parse_json_field(raw: str) -> Optional[dict[str, Any]]:
    """Parse optional JSON text input; return None when empty."""
    cleaned = raw.strip()
    if not cleaned:
        return None
    return json.loads(cleaned)


def ingest_section(api_base: str, webhook_base: str) -> None:
    st.subheader("Ingest")
    with st.form("ingest_form"):
        source_uri = st.text_input("Source URI", placeholder="s3://bucket/path/file.txt")
        callback_url = st.text_input("Callback URL (optional)")
        metadata_raw = st.text_area("Metadata JSON (optional)", height=120)
        submit = st.form_submit_button("Send Ingest")

        if submit:
            if not source_uri.strip():
                st.error("Source URI is required.")
                return

            try:
                metadata = parse_json_field(metadata_raw)
            except json.JSONDecodeError as exc:
                st.error(f"Invalid metadata JSON: {exc}")
                return

            payload: dict[str, Any] = {"source_uri": source_uri.strip()}
            if callback_url.strip():
                payload["callback_url"] = callback_url.strip()
            if metadata is not None:
                payload["metadata"] = metadata

            try:
                resp = run_async(
                    ingest_request(
                        api_base=api_base,
                        source_uri=payload["source_uri"],
                        callback_url=payload.get("callback_url"),
                        metadata=payload.get("metadata"),
                    )
                )
                render_response(resp)
                resp_json = resp.json()
                job_id = resp_json.get("job_id")
                if job_id:
                    st.session_state["last_ingest_job_id"] = job_id
                    events_placeholder = st.empty()
                    events: list[dict[str, Any]] = []

                    def _on_event(event: dict[str, Any]) -> None:
                        events.append(event)
                        lines = []
                        for e in events:
                            status = e.get("stage", "unknown")
                            msg = e.get("message") or e.get("type") or ""
                            lines.append(f"- **{status}**: {msg}")
                        events_placeholder.markdown("\n".join(lines))

                    with st.spinner("Listening for webhook events..."):
                        run_async(stream_job_events(webhook_base, job_id, _on_event))
                else:
                    st.info("No job_id returned; streaming skipped.")
            except Exception as exc:
                st.error(f"Request failed: {exc}")


def query_section(api_base: str) -> None:
    st.subheader("Query")
    with st.form("query_form"):
        query_text = st.text_input("Query text")
        callback_url = st.text_input("Callback URL (optional)")
        image_file = st.file_uploader(
            "Image (optional)", type=["png", "jpg", "jpeg", "gif", "webp"]
        )
        submit = st.form_submit_button("Send Query")

        if submit:
            if not query_text.strip():
                st.error("Query text is required.")
                return

            data: dict[str, str] = {"query": query_text.strip()}
            if callback_url.strip():
                data["callback_url"] = callback_url.strip()

            files = None
            if image_file is not None:
                content = image_file.getvalue()
                files = (
                    image_file.name,
                    content,
                    image_file.type or "application/octet-stream",
                )

            try:
                resp = run_async(
                    query_request(
                        api_base=api_base,
                        query_text=data["query"],
                        callback_url=data.get("callback_url"),
                        image=files,
                    )
                )
                render_response(resp)
            except Exception as exc:
                st.error(f"Request failed: {exc}")


def corpus_meta_section(api_base: str) -> None:
    st.subheader("Corpus Metadata")
    with st.form("corpus_meta_form"):
        corpus_id = st.text_input("Corpus ID")
        topics_raw = st.text_input("Topics (comma-separated)", placeholder="topic-a, topic-b")
        metadata_raw = st.text_area("Metadata JSON (optional)", height=120)
        submit = st.form_submit_button("Update Metadata")

        if submit:
            if not corpus_id.strip():
                st.error("Corpus ID is required.")
                return

            topics = [t.strip() for t in topics_raw.split(",") if t.strip()]
            if not topics:
                st.error("At least one topic is required.")
                return

            try:
                metadata = parse_json_field(metadata_raw)
            except json.JSONDecodeError as exc:
                st.error(f"Invalid metadata JSON: {exc}")
                return

            payload: dict[str, Any] = {"corpus_id": corpus_id.strip(), "topics": topics}
            if metadata is not None:
                payload["metadata"] = metadata

            try:
                resp = run_async(
                    corpus_meta_request(
                        api_base=api_base,
                        corpus_id=payload["corpus_id"],
                        topics=payload["topics"],
                        metadata=payload.get("metadata"),
                    )
                )
                render_response(resp)
            except Exception as exc:
                st.error(f"Request failed: {exc}")


def main() -> None:
    st.set_page_config(page_title="MCP RAG Client", page_icon="🧭", layout="centered")
    st.title("MCP RAG Client")
    st.caption("Call the FastAPI endpoints for ingest, query, and corpus metadata.")

    api_base = st.text_input("API base URL", value=DEFAULT_API_BASE).rstrip("/")
    webhook_base = st.text_input("Webhook base URL", value=DEFAULT_WEBHOOK_BASE).rstrip("/")
    if not api_base:
        st.error("API base URL is required.")
        return

    ingest_section(api_base, webhook_base)
    st.divider()
    query_section(api_base)
    st.divider()
    corpus_meta_section(api_base)


if __name__ == "__main__":
    main()
