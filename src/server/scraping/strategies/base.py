from typing import Any, Dict, List, Protocol, TYPE_CHECKING

if TYPE_CHECKING:
    from scraping.multipage_scraping import LinkCandidate


class SiteStrategy(Protocol):
    """
    Optional hooks a site can provide to adjust scraping/crawling:
    - filter_candidates: decide which extracted links are eligible before the LLM hint is applied; this is the main lever
      to keep the crawl on-topic and avoid queues exploding with irrelevant links.
    - prep_page: Playwright hook to make the page render the right content before HTML is captured (e.g., click "load more",
      expand accordions, scroll to trigger lazy loads).
    - mutate_config: last chance to adjust per-site knobs (depth, dynamic/static mode, limits, same-domain) before crawling.
    """

    def filter_candidates(
        self, current_url: str, candidates: List["LinkCandidate"]
    ) -> List["LinkCandidate"]:
        """
        Filter or reorder extracted links before enqueueing them.
        Use this to drop nav/ads/login links, keep only topical targets, and optionally sort by relevance.
        Return the list of links the crawler is allowed to follow for the current page.
        """
        ...

    def prep_page(
        self, page: Any
    ) -> None:  # pragma: no cover - Playwright hook
        """
        Playwright hook to mutate the page before HTML is captured for parsing.
        Typical actions: click "load more", paginate, expand accordions, accept cookies, or scroll to trigger lazy loads.
        """
        ...

    def mutate_config(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        """
        Modify the per-site runtime config before use (e.g., force dynamic rendering, lower depth, cap links per page,
        override same-domain, or adjust timeouts). Return the possibly adjusted config.
        """
        return cfg
