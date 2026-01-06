from __future__ import annotations

from collections import deque
from typing import Any, Callable, Dict, List, Tuple

from scraping.clean import CleaningState, build_cleaning_graph
from scraping.fetch import WaitUntil, fetch_dynamic_html, fetch_static_html
from scraping.link_select import select_links_by_hint
from scraping.parse import (
    LinkCandidate,
    extract_link_candidates,
    extract_visible_text,
    looks_like_js_app,
)


def scrape_one_page(
    url: str,
    mode: str = "auto",  # "static" | "dynamic" | "auto"
    min_text_len: int = 800,
    use_js_wait: WaitUntil = "networkidle",
    same_domain_for_links: bool = True,
    max_links_per_page: int = 50,
    prep_page: Callable[[Any], None] | None = None,
) -> Dict[str, Any]:
    """
    Scrape a single URL, handling static/dynamic in a generic way.
    Returns:
      - html : final HTML used
      - text : visible text extracted
      - links: next URLs discovered on the page (for crawling)
    """

    if mode not in {"static", "dynamic", "auto"}:
        raise ValueError("mode must be 'static', 'dynamic', or 'auto'")

    # Static only
    if mode == "static":
        html = fetch_static_html(url)
        text = extract_visible_text(html)
    # Dynamic only
    elif mode == "dynamic":
        html = fetch_dynamic_html(url, wait_until=use_js_wait, prep_page=prep_page)
        text = extract_visible_text(html)
    else:
        # Auto: try static first, inspect, maybe upgrade to JS
        html_static = fetch_static_html(url)
        text_static = extract_visible_text(html_static)

        if looks_like_js_app(html_static, text_static, min_text_len=min_text_len):
            try:
                html_dynamic = fetch_dynamic_html(
                    url, wait_until=use_js_wait, prep_page=prep_page
                )
                text_dynamic = extract_visible_text(html_dynamic)
                # Choose whichever has more content
                if len(text_dynamic) > len(text_static):
                    html, text = html_dynamic, text_dynamic
                else:
                    html, text = html_static, text_static
            except Exception:
                # dynamic failed, fallback to static
                html, text = html_static, text_static
        else:
            html, text = html_static, text_static

    link_candidates = extract_link_candidates(
        html,
        base_url=url,
        same_domain=same_domain_for_links,
        max_links=max_links_per_page,
    )
    links = [c["url"] for c in link_candidates]

    return {
        "url": url,
        "html": html,
        "text": text,
        "links": links,
        "link_candidates": link_candidates,
    }


def crawl_and_clean(
    start_url: str,
    depth: int,
    max_pages: int,
    same_domain: bool,
    max_links_per_page: int,
    link_selection_hint: str,
    cleaning_hint: str,
    filter_candidates: Callable[[str, List[LinkCandidate]], List[LinkCandidate]]
    | None = None,
    prep_page: Callable[[Any], None] | None = None,
    mode: str = "auto",
) -> Dict[str, str]:
    """
    Crawl from start_url up to `depth`, cleaning each page with the LLM.

    depth=0: only start_url
    depth=1: start_url + all links found on that page
    depth=2: plus links from those pages, etc.

    Returns:
      {url: cleaned_text}

    link_selection_hint:
      Natural-language instruction for which links to follow, e.g.
      "only links under the Resources section" or
      "follow article body references, ignore nav/footer".
    """
    graph = build_cleaning_graph()

    visited = set()
    results: Dict[str, str] = {}

    queue: deque[Tuple[str, int]] = deque()
    queue.append((start_url, 0))

    while queue and len(results) < max_pages:
        url, d = queue.popleft()
        if url in visited or d > depth:
            continue
        visited.add(url)

        print(f"\n[Depth {d}] Scraping: {url}")

        try:
            page = scrape_one_page(
                url,
                mode=mode,
                same_domain_for_links=same_domain,
                max_links_per_page=max_links_per_page,
                prep_page=prep_page,
            )
        except Exception as e:
            print(f"  Error scraping {url}: {e}")
            continue

        raw_text = page["text"]
        if not raw_text.strip():
            print("  No text found on page.")
            continue

        # Clean with LLM via LangGraph
        state: CleaningState = {
            "url": url,
            "raw_text": raw_text,
            "cleaning_hint": cleaning_hint,
            "cleaned_text": "",
        }
        final_state = graph.invoke(state)
        cleaned_text = final_state["cleaned_text"]
        results[url] = cleaned_text

        print(f"  Cleaned text length: {len(cleaned_text)} chars")
        print(f"  Found {len(page['links'])} links")

        # Enqueue next-level links if we haven't reached max depth
        if d < depth:
            allowed_candidates = select_links_by_hint(
                current_url=url,
                candidates=page["link_candidates"],
                hint=link_selection_hint,
                max_links=max_links_per_page,
                filter_fn=filter_candidates,
            )
            print(
                f"  Enqueuing {len(allowed_candidates)} links "
                f"(filtered from {len(page['link_candidates'])})"
            )
            for candidate in allowed_candidates:
                link = candidate["url"]
                if link not in visited:
                    queue.append((link, d + 1))

    return results


__all__ = ["scrape_one_page", "crawl_and_clean"]
