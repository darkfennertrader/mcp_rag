import hashlib
import html
import json
import os
import time
from typing import Any, Dict, List

import requests
import streamlit as st


st.set_page_config(page_title="Webhook Events Debugger", layout="centered")
st.title("Webhook Events Debugger")
st.caption("Select a job, connect, and watch its webhook events.")

default_base = os.getenv("WEBHOOK_BASE_URL", "http://localhost:8100").rstrip("/")
base_url = st.text_input(
    "Webhook base URL", value=default_base, help="Example: http://webhook:8100"
)

# One-time auto refresh on startup to clear any stale UI after container restarts.
if not st.session_state.get("refreshed_once"):
    st.session_state["refreshed_once"] = True
    _rerun_fn = getattr(st, "rerun", None) or getattr(st, "experimental_rerun", None)
    if _rerun_fn:
        _rerun_fn()

# Session state
st.session_state.setdefault("events", [])
st.session_state.setdefault("jobs", [])
st.session_state.setdefault("current_job", None)
st.session_state.setdefault("streaming", False)
st.session_state.setdefault("status_msg", "Disconnected")
st.session_state.setdefault("stop_flag", False)
st.session_state.setdefault("seen_events", set())
st.session_state.setdefault("initialized", False)
st.session_state.setdefault("recv_seq", 0)
st.session_state.setdefault("filter_phase", ["metadata", "sources", "query", "admin"])
st.session_state.setdefault("filter_severity", ["info", "warn", "error"])
st.session_state.setdefault("show_verbose", False)
st.session_state.setdefault("source_filter", "all")  # all | job | source
st.session_state.setdefault("refreshed_once", True)


def _rerun_now() -> None:
    fn = getattr(st, "rerun", None) or getattr(st, "experimental_rerun", None)
    if fn:
        fn()


def _reset_local_state() -> None:
    st.session_state["events"] = []
    st.session_state["jobs"] = []
    st.session_state["current_job"] = None
    st.session_state["streaming"] = False
    st.session_state["status_msg"] = "Disconnected"
    st.session_state["stop_flag"] = False
    st.session_state["seen_events"] = set()
    st.session_state["recv_seq"] = 0
    st.session_state["filter_phase"] = ["metadata", "sources", "query", "admin"]
    st.session_state["filter_severity"] = ["info", "warn", "error"]
    st.session_state["show_verbose"] = False
    st.session_state["source_filter"] = "all"


def _maybe_reset_on_start() -> None:
    if st.session_state.get("initialized"):
        return
    _reset_local_state()
    st.session_state["initialized"] = True
    if os.getenv("CLEAR_ON_START_UI_RESET_WEBHOOK", "").lower() in ("1", "true", "yes"):
        try:
            clean_base = (base_url or "").strip().rstrip("/")
            if clean_base and not clean_base.startswith("http"):
                clean_base = f"http://{clean_base}"
            url = f"{clean_base}/reset"
            requests.delete(url, timeout=(2, 4)).raise_for_status()
            st.info("Cleared webhook history on startup (UI).")
        except Exception:
            st.warning("Webhook reset on startup failed; continue with local reset only.")


_maybe_reset_on_start()

status_placeholder = st.empty()

with st.sidebar:
    st.subheader("Filters")
    st.session_state["filter_phase"] = st.multiselect(
        "Phase",
        options=["metadata", "sources", "query", "admin"],
        default=st.session_state.get("filter_phase") or ["metadata", "sources", "query", "admin"],
    )
    st.session_state["filter_severity"] = st.multiselect(
        "Severity",
        options=["info", "warn", "error"],
        default=st.session_state.get("filter_severity") or ["info", "warn", "error"],
    )
    st.session_state["source_filter"] = st.radio(
        "Scope",
        options=["all", "job", "source"],
        index={"all": 0, "job": 1, "source": 2}[st.session_state.get("source_filter", "all")],
        help="Filter between job-level events (no source_id) and per-source events.",
    )
    st.session_state["show_verbose"] = st.checkbox(
        "Show verbose events",
        value=bool(st.session_state.get("show_verbose")),
    )
    st.divider()
    st.subheader("Admin")
    active_ingest = not st.session_state.get("stop_flag") and (
        st.session_state.get("streaming")
        or any(
            (ev.get("status") or "").lower() in ("in_progress", "processing")
            for ev in st.session_state.get("events", [])
        )
    )
    clear_log_btn = st.button("Clear log", use_container_width=True)
    clear_history = st.button(
        "Clear webhook history",
        use_container_width=True,
        disabled=active_ingest,
    )
    if clear_log_btn:
        st.session_state["events"] = []
        st.session_state["seen_events"] = set()
        st.session_state["status_msg"] = "Log cleared"
        st.session_state["streaming"] = False
        st.session_state["stop_flag"] = True
    if clear_history and active_ingest:
        st.warning(
            "Cannot clear webhook history while ingest is running/streaming. Stop the stream or wait for completion."
        )
        clear_history = False
    if clear_history:
        # Stop any active stream before clearing to avoid UI hangs.
        st.session_state["stop_flag"] = True
        st.session_state["streaming"] = False
        try:
            clean_base = (base_url or "").strip().rstrip("/")
            if clean_base and not clean_base.startswith("http"):
                clean_base = f"http://{clean_base}"
            url = f"{clean_base}/reset"
            resp = requests.delete(url, timeout=(2, 4))
            resp.raise_for_status()
            st.success("Webhook history cleared.")
            st.session_state["events"] = []
            st.session_state["seen_events"] = set()
            st.session_state["jobs"] = []
            st.session_state["status_msg"] = "History cleared"
            st.session_state["streaming"] = False
            st.session_state["stop_flag"] = True
        except Exception as exc:
            # Fallback to localhost if user set docker-style host and we're likely on the host.
            fallback_attempted = False
            if "webhook" in (base_url or ""):
                try:
                    fallback_url = "http://localhost:8100/reset"
                    resp = requests.delete(fallback_url, timeout=(2, 4))
                    resp.raise_for_status()
                    fallback_attempted = True
                    st.success("Webhook history cleared via localhost fallback.")
                    st.session_state["events"] = []
                    st.session_state["seen_events"] = set()
                    st.session_state["jobs"] = []
                    st.session_state["status_msg"] = "History cleared"
                    st.session_state["streaming"] = False
                    st.session_state["stop_flag"] = True
                except Exception as exc2:
                    st.warning(f"Local UI cleared; webhook reset failed (localhost): {exc2}")
            if not fallback_attempted:
                st.warning(f"Local UI cleared; webhook reset failed: {exc}")
            # Always clear local state so the UI is responsive even if webhook is unreachable.
            st.session_state["events"] = []
            st.session_state["seen_events"] = set()
            st.session_state["jobs"] = []
            st.session_state["status_msg"] = "History cleared locally (webhook unreachable)"
            st.session_state["streaming"] = False
            st.session_state["stop_flag"] = True


def update_status() -> None:
    label, rows = derived_status_label()
    if st.session_state["streaming"]:
        rows_html = (
            "".join(
                f"<div><strong>{html.escape(src)}:</strong> {html.escape(stat)} — {html.escape(msg)}</div>"
                for src, stat, msg in rows
            )
            or "<div>No source events yet.</div>"
        )
        status_placeholder.markdown(
            """
            <style>
            .spin {
              display: inline-block;
              width: 14px;
              height: 14px;
              border: 2px solid #ccc;
              border-top-color: #000;
              border-radius: 50%;
              animation: spin 0.8s linear infinite;
            }
            @keyframes spin { to { transform: rotate(360deg); } }
            .status-lines { margin-top: 6px; display: grid; gap: 4px; }
            </style>
            <div style="display:flex;align-items:center;gap:8px;">
              <span class="spin"></span>
              <strong>Status:</strong>
              <span>"""
            + html.escape(label)
            + """</span>
            </div>
            <div class="status-lines">"""
            + rows_html
            + "</div>",
            unsafe_allow_html=True,
        )
    else:
        status_placeholder.markdown(f"**Status:** {label}")


def event_passes_filters(ev: dict[str, Any]) -> bool:
    phases = st.session_state.get("filter_phase") or []
    severities = st.session_state.get("filter_severity") or []
    source_filter = st.session_state.get("source_filter") or "all"
    show_verbose = bool(st.session_state.get("show_verbose"))
    if phases and ev.get("phase") not in phases:
        return False
    if severities and ev.get("severity") not in severities:
        return False
    if not show_verbose and str(ev.get("verbosity", "normal")).lower() == "verbose":
        return False
    if source_filter == "job" and ev.get("source_id"):
        return False
    if source_filter == "source" and not ev.get("source_id"):
        return False
    return True


def fetch_recent_jobs(base: str) -> List[dict[str, Any]]:
    try:
        resp = requests.get(f"{base}/jobs/recent", timeout=5)
        resp.raise_for_status()
        data = resp.json() or {}
        jobs = data.get("jobs") or data.get("job_ids") or []
        if jobs and isinstance(jobs[0], str):
            return [{"job_id": jid, "created_at": None} for jid in jobs]
        return jobs
    except Exception:
        st.session_state["status_msg"] = "Job list unavailable; retry refresh."
        return st.session_state.get("jobs", [])


def fetch_job_history(base: str, job_id: str) -> List[dict[str, Any]]:
    try:
        resp = requests.get(f"{base}/jobs/{job_id}", timeout=5)
        resp.raise_for_status()
        data = resp.json() or {}
        events = data.get("events") or []
        normalized = []
        for ev in events:
            ev = dict(ev)
            st.session_state["recv_seq"] += 1
            ev["received_at"] = st.session_state["recv_seq"]
            normalized.append(ev)
        return normalized
    except Exception:
        st.session_state["status_msg"] = "History unavailable; try again."
        return []


def render_events() -> None:
    events = st.session_state.get("events") or []
    filtered = [ev for ev in events if event_passes_filters(ev)]
    if not filtered:
        log_placeholder.info("No events to display with current filters.")
        return

    def severity_badge(sev: str) -> str:
        sev_norm = (sev or "").lower()
        palette = {
            "info": ("#E6F0FF", "#1A5AFF"),
            "warn": ("#FFF3E0", "#C66A00"),
            "error": ("#FFE6E6", "#C00000"),
        }
        bg, fg = palette.get(sev_norm, ("#EFEFEF", "#333333"))
        label = sev.upper() if sev else ""
        return (
            f"<span style="
            f"'padding:2px 8px;border-radius:12px;"
            f"background:{bg};color:{fg};font-size:12px;"
            f"font-weight:600;letter-spacing:0.3px;'>"
            f"{html.escape(label)}</span>"
        )

    with log_placeholder.container():
        header_cols = st.columns([1.2, 0.8, 0.8, 0.8, 1.2, 1.8])
        header_cols[0].markdown("**timestamp**")
        header_cols[1].markdown("**stage**")
        header_cols[2].markdown("**severity**")
        header_cols[3].markdown("**phase**")
        header_cols[4].markdown("**source_id**")
        header_cols[5].markdown("**type**")

        for idx, ev in enumerate(filtered):
            cols = st.columns([1.2, 0.8, 0.8, 0.8, 1.2, 1.8])
            cols[0].markdown(
                html.escape(str(ev.get("timestamp", ""))), unsafe_allow_html=True
            )
            cols[1].markdown(
                html.escape(str(ev.get("stage", ""))), unsafe_allow_html=True
            )
            cols[2].markdown(
                severity_badge(str(ev.get("severity", ""))), unsafe_allow_html=True
            )
            cols[3].markdown(
                html.escape(str(ev.get("phase", ""))), unsafe_allow_html=True
            )
            cols[4].markdown(
                html.escape(str(ev.get("source_id", "") or "")), unsafe_allow_html=True
            )
            cols[5].markdown(
                html.escape(str(ev.get("type", "") or "")), unsafe_allow_html=True
            )


def stream_events(base: str, jid: str):
    url = f"{base.rstrip('/')}/events/{jid}"
    st.session_state["streaming"] = True
    st.session_state["status_msg"] = "Streaming"
    st.session_state["stop_flag"] = False
    update_status()
    try:
        # Use a long read timeout to avoid disconnecting during lengthy ingest steps.
        with requests.get(url, stream=True, timeout=(5, 600)) as resp:
            resp.raise_for_status()
            for raw in resp.iter_lines(chunk_size=1):
                if st.session_state.get("stop_flag"):
                    break
                if not raw:
                    continue
                line = raw.decode("utf-8", errors="ignore")
                if not line.startswith("data:"):
                    continue
                payload = line.removeprefix("data:").strip()
                try:
                    parsed = json.loads(payload)
                    key = parsed.get("event_id") or json.dumps(parsed, sort_keys=True)
                    if key in st.session_state["seen_events"]:
                        continue
                    st.session_state["seen_events"].add(key)
                    st.session_state["recv_seq"] += 1
                    parsed["received_at"] = st.session_state["recv_seq"]
                    st.session_state["events"].append(parsed)
                    update_status()
                except json.JSONDecodeError:
                    st.session_state["events"].append(
                        {"status": "unknown", "message": payload}
                    )
                render_events()
    except requests.exceptions.ReadTimeout:
        st.session_state["status_msg"] = "Stream closed"
    except Exception:
        st.session_state["status_msg"] = "Stream closed"
    finally:
        st.session_state["streaming"] = False
        st.session_state["status_msg"] = "Stream closed"
        update_status()


def status_text() -> str:
    if st.session_state["streaming"]:
        return "Streaming"
    return st.session_state["status_msg"] or "Idle"


def derived_status_label() -> tuple[str, list[tuple[str, str, str]]]:
    if st.session_state.get("stop_flag") and not st.session_state.get("streaming"):
        label = st.session_state.get("status_msg") or "Finished"
        return label, []
    events = st.session_state.get("events") or []
    if not events:
        label = status_text()
        return label, []

    # Latest event per source (including job-level if any).
    latest: dict[str, dict[str, Any]] = {}
    for ev in reversed(events):
        sid = ev.get("source_id") or "job"
        if sid not in latest:
            latest[sid] = ev

    rows: list[tuple[str, str, str]] = []
    for sid, ev in latest.items():
        msg = ev.get("message") or ""
        rows.append((sid if sid != "job" else "(job)", ev.get("stage") or "", msg))
    rows.sort(key=lambda r: r[0])

    last = events[-1]
    stage = (last.get("stage") or "").lower()
    if stage in ("completed", "terminated", "failed"):
        if stage == "completed":
            prefix = "Finished"
        elif stage == "failed":
            prefix = "Finished (failed)"
        else:
            prefix = "Finished (terminated)"
    else:
        prefix = "In progress"
    return prefix, rows


controls = st.container()
with controls:
    if not st.session_state["jobs"]:
        st.session_state["jobs"] = fetch_recent_jobs(base_url)

    def _format_job(job: Any) -> str:
        if not job:
            return ""
        if isinstance(job, str):
            return job
        created = job.get("created_at") or "unknown"
        jid = job.get("job_id") or ""
        return f"{created} — {jid}"

    selected_job = st.selectbox(
        "Job ID",
        options=st.session_state["jobs"],
        index=0 if st.session_state["jobs"] else None,
        placeholder="Select a job to stream",
        format_func=_format_job,
    )

    with st.container(horizontal=True):
        refresh = st.button("Refresh jobs", type="secondary")
        connect = st.button("Connect")
        stop = st.button("Stop", type="secondary")

    if refresh:
        st.session_state["jobs"] = fetch_recent_jobs(base_url)
        st.rerun()

# Place the log/table directly beneath the job selection controls.
log_placeholder = st.empty()

if stop:
    st.session_state["stop_flag"] = True
    st.session_state["streaming"] = False
    st.session_state["status_msg"] = "Finished"
    update_status()
    st.rerun()

if connect and selected_job:
    job_id_raw = selected_job.get("job_id") if isinstance(selected_job, dict) else selected_job
    job_id = str(job_id_raw) if job_id_raw is not None else ""
    if not job_id:
        st.error("No job_id selected.")
    else:
        st.session_state["current_job"] = job_id
        st.session_state["stop_flag"] = False
        st.session_state["status_msg"] = "Streaming"
        # Reset state to only show the selected job and stream live events (no history preload to avoid batching)
        st.session_state["events"] = []
        st.session_state["seen_events"] = set()
        update_status()
        stream_events(base_url, job_id)

if not st.session_state.get("streaming"):
    render_events()
    if st.session_state.get("events"):
        st.download_button(
            "Download events JSON",
            data=json.dumps(st.session_state["events"], ensure_ascii=False, indent=2),
            file_name="webhook-events.json",
            mime="application/json",
        )
# Ensure status is shown on initial load or after stop
update_status()
