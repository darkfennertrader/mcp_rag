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


class ForexFactoryStrategy:
    """Keep only news/story links and expand the listing via Playwright."""

    nav_paths = {
        "/",
        "/news",
        "/forums",
        "/trades",
        "/calendar",
        "/market",
        "/brokers",
        "/search",
        "/create-account",
        "/timezone",
        "/login",
        "/account",
    }

    def filter_candidates(
        self, current_url: str, candidates: List["LinkCandidate"]
    ) -> List["LinkCandidate"]:
        filtered: List["LinkCandidate"] = []
        for c in candidates:
            parsed = urlparse(c["url"])
            c_domain = _normalize_domain(parsed.netloc)
            path_norm = (parsed.path or "/").rstrip("/") or "/"

            if c_domain.endswith("forexfactory.com"):
                if path_norm in self.nav_paths:
                    continue
                if path_norm == "/news" or path_norm.startswith("/news/"):
                    filtered.append(c)
                continue
            # External story links are kept
            filtered.append(c)
        return filtered

    def prep_page(
        self, page: Any, max_clicks: int = 10, wait_ms: int = 750
    ) -> None:
        selectors = [
            "button:has-text('Load more')",
            "button:has-text('More')",
            "button.load-more",
            "a:has-text('Load more')",
            "a:has-text('More')",
        ]
        for _ in range(max_clicks):
            try:
                page.evaluate("window.scrollTo(0, document.body.scrollHeight);")
            except Exception:
                pass
            btn = None
            for sel in selectors:
                btn = page.query_selector(sel)
                if btn:
                    break
            if not btn:
                break
            try:
                btn.click()
                page.wait_for_timeout(wait_ms)
            except Exception:
                break

    def mutate_config(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        return cfg


# Re-export for loader convenience
__all__ = ["ForexFactoryStrategy", "SiteStrategy"]
