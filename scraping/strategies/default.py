from __future__ import annotations

from typing import Any, Dict, List, TYPE_CHECKING

from .base import SiteStrategy

if TYPE_CHECKING:
    from scraping.multipage_scraping import LinkCandidate


class DefaultStrategy:
    """No-op strategy used as a safe fallback."""

    def filter_candidates(
        self, current_url: str, candidates: List["LinkCandidate"]
    ) -> List["LinkCandidate"]:
        return candidates

    def prep_page(self, page: Any) -> None:  # pragma: no cover - Playwright hook
        return

    def mutate_config(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        return cfg


__all__ = ["DefaultStrategy", "SiteStrategy"]
