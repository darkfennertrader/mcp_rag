"""Site strategy registry.

Each domain/site_key can have its own strategy class implemented under
scraping/strategies/*. Keep YAML for data-only settings; wire behavioral
hooks via this registry (or via strategy_class/strategy_module in YAML).
"""

from typing import Dict

from scraping.strategies import (
    BoardGameGeekForumStrategy,
    BoardGameGeekStrategy,
    DefaultStrategy,
    ForexFactoryStrategy,
    SiteStrategy,
)

# Map site keys or domains to strategy instances. Adjust keys to match
# entries in site_configs.yml (site_key or domain).
STRATEGIES: Dict[str, SiteStrategy] = {
    # Generic fallback
    "default": DefaultStrategy(),
    "forexfactory.com": ForexFactoryStrategy(),
    "boardgamegeek.com": BoardGameGeekStrategy(),
    "boardgamegeek.com.forums": BoardGameGeekForumStrategy(),
}

__all__ = ["STRATEGIES", "SiteStrategy"]
