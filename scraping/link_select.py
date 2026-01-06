from __future__ import annotations

import json
import textwrap
from typing import Callable, List, Optional

from scraping.parse import LinkCandidate


def build_link_selection_prompt(
    current_url: str, hint: str, candidates: List[LinkCandidate]
) -> str:
    rows = []
    for idx, c in enumerate(candidates):
        rows.append(
            f"- [{idx}] url: {c['url']}\n"
            f"  anchor: {c['anchor_text'] or '(empty)'}\n"
            f"  heading: {c['heading_text'] or '(none)'}\n"
            f"  context: {c['context_text'] or '(none)'}"
        )
    candidates_block = "\n".join(rows)

    prompt = f"""
    You are selecting which links a crawler should follow from the page:
    {current_url}

    The user instruction is:
    \"\"\"{hint}\"\"\"

    Consider anchor text, nearby heading, and the short context.
    Only choose links that satisfy the instruction. Ignore irrelevant links.

    Candidates:
    {candidates_block}

    Respond with STRICT JSON only:
    {{"allowed_urls": ["<url1>", "<url2>", ...]}}
    - Use only URLs from the candidate list.
    - If none match, return an empty list.
    - Do not add comments or extra keys.
    """
    return textwrap.dedent(prompt).strip()


def apply_site_filters(
    current_url: str,
    candidates: List[LinkCandidate],
    filter_fn: Callable[[str, List[LinkCandidate]], List[LinkCandidate]] | None,
) -> List[LinkCandidate]:
    """
    Apply optional site-specific link filters before LLM filtering.
    Keeps the core crawler generic.
    """
    if filter_fn:
        try:
            return filter_fn(current_url, candidates)
        except Exception:
            return candidates
    return candidates


def select_links_by_hint(
    current_url: str,
    candidates: List[LinkCandidate],
    hint: Optional[str],
    max_links: int,
    filter_fn: Callable[[str, List[LinkCandidate]], List[LinkCandidate]] | None = None,
) -> List[LinkCandidate]:
    candidates = apply_site_filters(current_url, candidates, filter_fn)

    if not candidates or max_links <= 0:
        return []

    if not hint or not hint.strip():
        return candidates[:max_links]

    prompt = build_link_selection_prompt(current_url, hint.strip(), candidates)
    from scraping.llm import get_llm

    llm = get_llm()
    try:
        response = llm.invoke(prompt)
        content = getattr(response, "content", str(response))
        data = json.loads(content)
        allowed_urls = data.get("allowed_urls", [])
    except Exception:
        allowed_urls = []

    allowed_set = set(allowed_urls)
    filtered = [c for c in candidates if c["url"] in allowed_set]

    # Fallback: if model returned nothing useful, keep the top candidates
    if not filtered:
        filtered = candidates[:max_links]

    return filtered[:max_links]


__all__ = [
    "build_link_selection_prompt",
    "apply_site_filters",
    "select_links_by_hint",
]
