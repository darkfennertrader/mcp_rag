import json
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import SecretStr, ValidationError
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from .schemas import LabelSet

DEFAULT_TEMPERATURE = 0.0


def run_stub_labeler(
    text: str,
    manual_meta: dict[str, Any],
    taxonomies: dict[str, Any],
    *,
    doc_type: str | None = None,
    version: str | None = None,
) -> dict[str, list[str]]:
    """Simple heuristic labeler seeded from manual metadata and taxonomies."""
    doc_type = doc_type.lower() if isinstance(doc_type, str) else doc_type
    labels = {"service": [], "domain": [], "family": []}
    for key, target in (
        ("services", "service"),
        ("domains", "domain"),
        ("family", "family"),
    ):
        meta_values = manual_meta.get(key) or []
        if meta_values:
            labels[target] = [str(v) for v in meta_values if v]
    # Fallback to first taxonomy option if no manual labels.
    for key, target in (
        ("services", "service"),
        ("domains", "domain"),
        ("family", "family"),
    ):
        if not labels[target]:
            options = taxonomies.get(key) or []
            if options and isinstance(options, list):
                first = options[0]
                if isinstance(first, dict) and first.get("type"):
                    labels[target] = [str(first["type"])]
    # Ensure at least one placeholder label to avoid empty payloads.
    for target, values in labels.items():
        if not values:
            labels[target] = ["unspecified"]
    # Optional derived doc_type/version/language from manual metadata if present.
    derived_doc_type = doc_type or manual_meta.get("type") or manual_meta.get("doc_type")
    extra = {
        "doc_type": derived_doc_type,
        "version": version if version is not None else manual_meta.get("version"),
        "language": manual_meta.get("language"),
    }
    labels.update({k: [str(v)] for k, v in extra.items() if v})
    return labels


def _merge_label_results(
    fallback: dict[str, list[str]], raw: dict[str, Any]
) -> dict[str, list[str]]:
    def _to_list(value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return [str(v) for v in value if v]
        return [str(value)]

    merged: dict[str, list[str]] = {
        key: list(fallback.get(key) or [])
        for key in ("service", "domain", "family")
    }
    for key in ("service", "domain", "family"):
        values = _to_list(raw.get(key) or raw.get(f"{key}s"))
        if values:
            merged[key] = values

    for key in ("doc_type", "version", "language"):
        values = _to_list(raw.get(key))
        if values:
            merged[key] = values
        elif fallback.get(key):
            merged[key] = fallback[key]

    for key in ("service", "domain", "family"):
        if not merged.get(key):
            merged[key] = ["unspecified"]
    return merged


def _apply_limits(
    labels: dict[str, list[str]],
    *,
    max_services: int | None,
    max_domains: int | None,
    max_family: int | None,
) -> dict[str, list[str]]:
    def _limit(items: list[str], limit: int | None) -> list[str]:
        if limit is None or limit <= 0:
            return items
        return items[:limit]

    return {
        "service": _limit(labels.get("service") or [], max_services),
        "domain": _limit(labels.get("domain") or [], max_domains),
        "family": _limit(labels.get("family") or [], max_family),
        "doc_type": labels.get("doc_type") or [],
        "version": labels.get("version") or [],
        "language": labels.get("language") or [],
    }


async def _call_openai_labeler(
    *,
    text: str,
    manual_meta: dict[str, Any],
    taxonomies: dict[str, Any],
    model: str,
    api_key: str,
    client: Any,
    temperature: float = DEFAULT_TEMPERATURE,
    max_services: int | None = None,
    max_domains: int | None = None,
    max_family: int | None = None,
    doc_type: str | None = None,
    version: str | None = None,
) -> dict[str, Any]:
    if not api_key:
        raise ValueError("METADATA_LABELER_API_KEY not configured for metadata labeler")
    if not model:
        raise ValueError("METADATA_LABELER_MODEL not configured for metadata labeler")

    llm = ChatOpenAI(
        model=model,
        api_key=SecretStr(api_key) if isinstance(api_key, str) else api_key,
        temperature=temperature,
    ).with_structured_output(LabelSet, strict=True)
    messages = [
        SystemMessage(
            content=(
                "You are a metadata labeler. Return JSON matching the provided schema "
                "with arrays: service, domain, family, doc_type, version, language. "
                "Prefer manual_metadata and taxonomies; otherwise infer from the chunk. "
                "Use short, meaningful labels. Use the provided doc_type and version if present; "
                "only infer language."
            )
        ),
        HumanMessage(
            content=json.dumps(
                {
                    "chunk": text[:2000],
                    "manual_metadata": manual_meta,
                    "taxonomies": taxonomies,
                    "limits": {
                        "max_services": max_services,
                        "max_domains": max_domains,
                        "max_family": max_family,
                    },
                    "doc_type": doc_type,
                    "version": version,
                },
                ensure_ascii=False,
            )
        ),
    ]
    try:
        resp = await llm.ainvoke(messages)
    except ValidationError as exc:
        raise RuntimeError(f"metadata labeler schema validation failed: {exc}") from exc
    except Exception as exc:
        raise RuntimeError(f"openai labeler request failed: {exc}") from exc

    if resp is None:
        raise RuntimeError("metadata labeler returned empty response")
    if isinstance(resp, LabelSet):
        return resp.model_dump()
    # Defensive: handle unexpected return shape
    try:
        return LabelSet.model_validate(resp).model_dump()
    except Exception as exc:
        raise RuntimeError("metadata labeler returned invalid structured response") from exc


async def label_chunks(
    *,
    chunks: list[str],
    manual_meta: dict[str, Any],
    taxonomies: dict[str, Any],
    model: str,
    api_key: str,
    client: Any,
    labeler_conf: dict[str, Any] | None = None,
    doc_type: str | None = None,
    version: str | None = None,
) -> list[dict[str, list[str]]]:
    """Label chunks using OpenAI; merges with stub for required fields."""
    labeler_conf = labeler_conf or {}
    doc_type_norm = doc_type.lower() if isinstance(doc_type, str) else None
    try:
        temperature = float(
            labeler_conf.get("temperature", DEFAULT_TEMPERATURE)
        )
    except Exception:
        temperature = DEFAULT_TEMPERATURE

    def _as_int(value: Any) -> int | None:
        try:
            if value is None:
                return None
            val = int(value)
            return val if val >= 0 else None
        except Exception:
            return None

    max_services = _as_int(labeler_conf.get("max_services"))
    max_domains = _as_int(labeler_conf.get("max_domains"))
    max_family = _as_int(labeler_conf.get("max_family"))
    use_stub = (
        not api_key or not model or str(model).lower() == "stub"
    )
    results: list[dict[str, list[str]]] = []

    if use_stub:
        for chunk in chunks:
            labels = run_stub_labeler(
                chunk, manual_meta, taxonomies, doc_type=doc_type_norm, version=version
            )
            results.append(
                _apply_limits(labels, max_services=max_services, max_domains=max_domains, max_family=max_family)
            )
        return results

    graph = _build_langgraph_labeler(
        model=model,
        api_key=api_key,
        temperature=temperature,
        max_services=max_services,
        max_domains=max_domains,
        max_family=max_family,
        client=client,
        doc_type=doc_type_norm,
        version=version,
        force_stub=False,
    )
    for chunk in chunks:
        raw = await graph.ainvoke(
            {
                "chunk": chunk,
                "manual_meta": manual_meta,
                "taxonomies": taxonomies,
            }
        )
        labels_raw = raw.get("labels") or {}
        merged = _merge_label_results(
            run_stub_labeler(
                chunk, manual_meta, taxonomies, doc_type=doc_type_norm, version=version
            ),
            labels_raw,
        )
        merged["doc_type"] = [doc_type_norm] if doc_type_norm else []
        if version:
            merged["version"] = [version]
        results.append(
            _apply_limits(
                merged,
                max_services=max_services,
                max_domains=max_domains,
                max_family=max_family,
            )
        )
    return results


def _build_langgraph_labeler(
    *,
    model: str,
    api_key: str,
    temperature: float,
    max_services: int | None,
    max_domains: int | None,
    max_family: int | None,
    client: Any,
    doc_type: str | None,
    version: str | None,
    force_stub: bool = False,
):

    class LabelState(TypedDict, total=False):
        chunk: str
        manual_meta: dict[str, Any]
        taxonomies: dict[str, Any]
        labels: dict[str, Any]

    async def _label_node(state: LabelState) -> LabelState:
        if force_stub:
            labels = run_stub_labeler(
                state.get("chunk") or "",
                state.get("manual_meta") or {},
                state.get("taxonomies") or {},
                doc_type=doc_type,
                version=version,
            )
        else:
            labels = await _call_openai_labeler(
                text=state.get("chunk") or "",
                manual_meta=state.get("manual_meta") or {},
                taxonomies=state.get("taxonomies") or {},
                model=model,
                api_key=api_key,
                client=client,
                temperature=temperature,
                max_services=max_services,
                max_domains=max_domains,
                max_family=max_family,
                doc_type=doc_type,
                version=version,
            )
        return {
            "chunk": state.get("chunk", ""),
            "manual_meta": state.get("manual_meta", {}),
            "taxonomies": state.get("taxonomies", {}),
            "labels": labels,
        }

    graph = StateGraph(LabelState)
    graph.add_node("label", _label_node)
    graph.set_entry_point("label")
    graph.add_edge("label", END)
    return graph.compile()
