from __future__ import annotations

from typing import List, TypedDict
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup


def extract_visible_text(html: str) -> str:
    """Convert HTML into normalized visible text."""
    soup = BeautifulSoup(html, "html.parser")

    # Remove obvious non-content tags
    for tag in soup(["script", "style", "noscript", "iframe"]):
        tag.decompose()

    text = soup.get_text(separator="\n")

    # Normalize whitespace
    lines = [line.strip() for line in text.splitlines()]
    non_empty = [line for line in lines if line]
    normalized = "\n".join(non_empty)

    return normalized


def looks_like_js_app(html: str, text: str, min_text_len: int = 800) -> bool:
    """
    Heuristic to decide if we should re-fetch with JS rendering.
    - Very little text
    - Common SPA/JS-app markers in the HTML
    - 'enable JavaScript' warnings, etc.
    """
    if len(text) < min_text_len:
        return True

    js_markers = [
        'id="root"',
        'id="app"',
        'id="__next"',
        "data-reactroot",
        "__NUXT__",
        "Next.js",
        "ReactDOM.render",
        "vue-app",
        "Please enable JavaScript",
        "requires JavaScript",
    ]
    if any(marker in html for marker in js_markers):
        return True

    return False


class LinkCandidate(TypedDict):
    url: str
    anchor_text: str
    heading_text: str
    context_text: str


def extract_link_candidates(
    html: str,
    base_url: str,
    same_domain: bool = True,
    max_links: int = 10,
) -> List[LinkCandidate]:
    """
    Extract HTTP/HTTPS links plus light context (anchor, nearest heading,
    short surrounding text). Optionally restrict to same domain and cap count.
    """
    soup = BeautifulSoup(html, "html.parser")
    base_domain = urlparse(base_url).netloc

    candidates: List[LinkCandidate] = []

    for a in soup.find_all("a", href=True):
        raw_href = a.get("href")
        href = ""
        if isinstance(raw_href, list):
            href = " ".join(str(part) for part in raw_href).strip()
        elif isinstance(raw_href, str):
            href = raw_href.strip()

        if not href:
            continue

        # Skip non-navigational URLs
        if href.startswith("#"):
            continue
        if href.startswith(("mailto:", "tel:", "javascript:")):
            continue

        abs_url = urljoin(base_url, href)
        parsed = urlparse(abs_url)

        if parsed.scheme not in ("http", "https"):
            continue

        if same_domain and parsed.netloc != base_domain:
            continue

        anchor_text = a.get_text(" ", strip=True)
        heading = a.find_parent(["h1", "h2", "h3", "h4", "h5", "h6"])
        heading_text = heading.get_text(" ", strip=True) if heading else ""

        context_parent = a.find_parent(["p", "li", "div"])
        context_text = (
            context_parent.get_text(" ", strip=True) if context_parent else ""
        )

        candidates.append(
            LinkCandidate(
                url=abs_url,
                anchor_text=anchor_text,
                heading_text=heading_text,
                context_text=context_text[:300],
            )
        )

    # Deduplicate by URL while preserving order
    seen = set()
    deduped: List[LinkCandidate] = []
    for c in candidates:
        if c["url"] not in seen:
            seen.add(c["url"])
            deduped.append(c)
            if max_links and len(deduped) >= max_links:
                break

    return deduped


__all__ = [
    "extract_visible_text",
    "looks_like_js_app",
    "extract_link_candidates",
    "LinkCandidate",
]
