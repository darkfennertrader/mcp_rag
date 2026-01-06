from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, List

# Ensure project root is on sys.path so `scraping` package imports succeed
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from scraping.config_loader import (
    RuntimeConfig,
    build_runtime_config,
    load_site_configs,
)
from scraping.crawl import crawl_and_clean
from scraping.parse import LinkCandidate


def main(
    site_key: str,
    domain: str,
    start_url: str,
    depth: int,
    link_selection_hint: str,
    cleaning_hint: str,
    same_domain: bool,
    max_pages: int,
    max_links_per_page: int,
    filter_candidates: (
        Callable[[str, List[LinkCandidate]], List[LinkCandidate]] | None
    ) = None,
    prep_page: Callable[[object], None] | None = None,
    mode: str = "auto",
):
    print(
        f"Starting multi-page crawl and clean from: {start_url} "
        f"(site_key={site_key}, domain={domain})"
    )

    results = crawl_and_clean(
        start_url,
        depth=depth,
        max_pages=max_pages,
        same_domain=same_domain,
        max_links_per_page=max_links_per_page,
        link_selection_hint=link_selection_hint,
        cleaning_hint=cleaning_hint,
        filter_candidates=filter_candidates,
        mode=mode,  # "static", "dynamic", or "auto"
        prep_page=prep_page,
    )

    for url, cleaned in results.items():
        print("\n==============================")
        print(f"URL: {url}")
        print("==============================")
        print(cleaned)


if __name__ == "__main__":
    site_cfgs = load_site_configs()
    if not site_cfgs:
        raise RuntimeError(
            "No site configs found. Add entries under 'sites' in scraping/site_configs.yml."
        )
    # <<< Set your site key (as it appears in site_configs.yml) here >>>
    target_site_key = "boardgamegeek.com.forums"
    # <<< END manual site selection >>>
    if target_site_key not in site_cfgs:
        available = ", ".join(sorted(site_cfgs)) or "none"
        raise RuntimeError(
            f"Site '{target_site_key}' not found in site_configs.yml. Available: {available}"
        )
    runtime_cfg: RuntimeConfig = build_runtime_config(
        target_site_key, site_cfgs[target_site_key]
    )

    main(**runtime_cfg.to_kwargs())
