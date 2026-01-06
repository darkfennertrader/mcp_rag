from __future__ import annotations

from typing import Any, Dict, List, TYPE_CHECKING
from urllib.parse import urlparse

from .base import SiteStrategy

if TYPE_CHECKING:
    from scraping.multipage_scraping import LinkCandidate


def _normalize_domain(host: str) -> str:
    host = host.lower()
    if host.startswith("www."):
        return host[4:]
    return host


class BoardGameGeekStrategy:
    """Default BGG strategy: no-op placeholders for consistency."""

    def filter_candidates(
        self, current_url: str, candidates: List["LinkCandidate"]
    ) -> List["LinkCandidate"]:
        return candidates

    def prep_page(self, page: Any) -> None:  # pragma: no cover - Playwright hook
        return

    def mutate_config(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        # Keep defaults; no extra tweaks needed for the base game page.
        return cfg


class BoardGameGeekForumStrategy:
    """Forum strategy: force dynamic render and keep only thread/pagination links."""

    def filter_candidates(
        self, current_url: str, candidates: List["LinkCandidate"]
    ) -> List["LinkCandidate"]:
        filtered: List["LinkCandidate"] = []
        base_domain = _normalize_domain(urlparse(current_url).netloc)
        for c in candidates:
            parsed = urlparse(c["url"])
            if _normalize_domain(parsed.netloc) != base_domain:
                continue
            path = parsed.path or ""
            if "/thread/" in path or "/forums/" in path:
                filtered.append(c)
                continue
            # allow pagination on the same forum listing
            if "page=" in (parsed.query or "") and "/forums/" in path:
                filtered.append(c)
        return filtered

    def prep_page(self, page: Any) -> None:  # pragma: no cover - Playwright hook
        return

    def mutate_config(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        cfg = dict(cfg)
        # Force dynamic rendering to capture JS-loaded forum listings.
        cfg["mode"] = "dynamic"
        return cfg


__all__ = [
    "BoardGameGeekStrategy",
    "BoardGameGeekForumStrategy",
    "SiteStrategy",
]
