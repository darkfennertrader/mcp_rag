from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, cast
from urllib.parse import urlparse

import yaml

from scraping.strategies import SiteStrategy

# Ensure project root on sys.path for package imports when running as a script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))


class SiteConfig(dict):  # TypedDict with runtime mutability needs dict base
    domain: str
    start_url: str
    depth: int
    link_selection_hint: str
    cleaning_hint: str
    max_links_per_page: int
    same_domain: bool
    max_pages: int
    mode: str
    prep_page: Callable[[Any], None]
    filter_candidates: Callable[[str, List[Any]], List[Any]]
    strategy: Any
    strategy_class: str
    strategy_module: str


@dataclass
class RuntimeConfig:
    site_key: str
    domain: str
    start_url: str
    depth: int
    link_selection_hint: str
    cleaning_hint: str
    same_domain: bool
    max_pages: int
    max_links_per_page: int
    mode: str = "auto"
    prep_page: Callable[[Any], None] | None = None
    filter_candidates: Callable[[str, List[Any]], List[Any]] | None = None

    def to_kwargs(self) -> Dict[str, Any]:
        return {
            "site_key": self.site_key,
            "domain": self.domain,
            "start_url": self.start_url,
            "depth": self.depth,
            "link_selection_hint": self.link_selection_hint,
            "cleaning_hint": self.cleaning_hint,
            "same_domain": self.same_domain,
            "max_pages": self.max_pages,
            "max_links_per_page": self.max_links_per_page,
            "prep_page": self.prep_page,
            "mode": self.mode,
            "filter_candidates": self.filter_candidates,
        }


def _load_yaml_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = yaml.safe_load(path.read_text()) or {}
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def load_site_configs_yaml() -> Dict[str, SiteConfig]:
    """
    Load simple per-site settings (hints, limits) from scraping/site_configs.yml.
    Keys are arbitrary site IDs; each entry should include a domain.
    """
    path = Path(__file__).with_name("site_configs.yml")
    data = _load_yaml_config(path)
    raw_sites = data.get("sites") or data.get("site_configs") or {}
    if not isinstance(raw_sites, dict):
        return {}
    cleaned: Dict[str, SiteConfig] = {}
    for site_key, cfg in raw_sites.items():
        if not isinstance(cfg, dict):
            continue
        key_str = str(site_key)
        cfg_copy: SiteConfig = cast(SiteConfig, dict(cfg))
        domain_value = cfg_copy.get("domain")
        if domain_value:
            cfg_copy["domain"] = normalize_domain(str(domain_value))
        else:
            start_url = cfg_copy.get("start_url")
            if isinstance(start_url, str):
                parsed = urlparse(start_url)
                if parsed.netloc:
                    cfg_copy["domain"] = normalize_domain(parsed.netloc)
        cleaned[key_str] = cfg_copy
    return cleaned


def load_site_configs_python() -> Dict[str, SiteConfig]:
    """
    Load site configs (with callable filters) from scraping/site_configs.py.
    """
    path = Path(__file__).with_name("site_configs.py")
    if not path.exists():
        return {}
    spec = importlib.util.spec_from_file_location("site_configs_local", path)
    if not spec or not spec.loader:
        return {}
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    configs = getattr(module, "SITE_CONFIGS", {})
    return configs if isinstance(configs, dict) else {}


def load_site_strategies_python() -> Dict[str, SiteStrategy]:
    """
    Load strategy instances from scraping/site_configs.py (STRATEGIES dict).
    """
    path = Path(__file__).with_name("site_configs.py")
    if not path.exists():
        return {}
    spec = importlib.util.spec_from_file_location("site_configs_local", path)
    if not spec or not spec.loader:
        return {}
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    strategies = getattr(module, "STRATEGIES", {})
    return strategies if isinstance(strategies, dict) else {}


def normalize_domain(host: str) -> str:
    host = host.lower()
    if host.startswith("www."):
        return host[4:]
    return host


def load_site_configs() -> Dict[str, SiteConfig]:
    """
    Merge YAML-defined site configs with Python ones (Python overrides)
    and attach any strategies (Python or YAML-specified).
    """
    yaml_cfgs = load_site_configs_yaml()
    py_cfgs = load_site_configs_python()
    py_strategies = load_site_strategies_python()

    merged: Dict[str, SiteConfig] = {**yaml_cfgs}
    for site_key, cfg in py_cfgs.items():
        base = merged.get(site_key, {})
        base.update(cfg)
        merged[site_key] = cast(SiteConfig, base)

    # Normalize domains and attach strategies
    for site_key, cfg in list(merged.items()):
        cfg = dict(cfg)
        domain_value = cfg.get("domain")
        if domain_value:
            cfg["domain"] = normalize_domain(str(domain_value))
        elif cfg.get("start_url"):
            parsed = urlparse(str(cfg["start_url"]))
            if parsed.netloc:
                cfg["domain"] = normalize_domain(parsed.netloc)

        domain_raw = cfg.get("domain")
        domain = str(domain_raw) if domain_raw else ""

        strategy: SiteStrategy | None = None
        if site_key in py_strategies:
            strategy = py_strategies[site_key]
        elif domain and domain in py_strategies:
            strategy = py_strategies[domain]

        if not strategy:
            strategy = py_strategies.get("default")

        if strategy:
            cfg["strategy"] = strategy  # type: ignore[index]
            if callable(
                getattr(strategy, "filter_candidates", None)
            ) and not cfg.get("filter_candidates"):
                cfg["filter_candidates"] = strategy.filter_candidates  # type: ignore[assignment]
            if callable(getattr(strategy, "prep_page", None)) and not cfg.get(
                "prep_page"
            ):
                cfg["prep_page"] = strategy.prep_page  # type: ignore[assignment]

        merged[site_key] = cast(SiteConfig, cfg)

    # Let strategies adjust configs if they expose mutate_config
    for site_key, cfg in list(merged.items()):
        strategy = cfg.get("strategy")
        mutate = getattr(strategy, "mutate_config", None)
        if callable(mutate):
            try:
                merged[site_key] = cast(SiteConfig, mutate(dict(cfg)))
            except Exception:
                merged[site_key] = cfg
    return merged


def get_site_config(site_key: str) -> SiteConfig:
    cfg = load_site_configs().get(site_key)
    if cfg is None:
        available = ", ".join(sorted(load_site_configs().keys())) or "none"
        raise RuntimeError(
            f"No site config found for '{site_key}'. "
            f"Define it in site_configs.yml under 'sites'. Available: {available}"
        )
    return cfg


def require_site_field(cfg: SiteConfig, key: str, site_key: str) -> Any:
    if key not in cfg or cfg[key] is None:
        raise RuntimeError(
            f"Missing required field '{key}' for site '{site_key}' in site_configs.yml"
        )
    return cfg[key]


def build_runtime_config(site_key: str, cfg: SiteConfig) -> RuntimeConfig:
    """Validate and normalize the fields needed to invoke main()."""
    start_url = str(require_site_field(cfg, "start_url", site_key))
    depth = int(require_site_field(cfg, "depth", site_key))
    link_selection_hint = str(
        require_site_field(cfg, "link_selection_hint", site_key)
    )
    cleaning_hint = str(require_site_field(cfg, "cleaning_hint", site_key))
    same_domain = bool(require_site_field(cfg, "same_domain", site_key))
    max_pages = int(require_site_field(cfg, "max_pages", site_key))
    max_links_per_page = int(
        require_site_field(cfg, "max_links_per_page", site_key)
    )
    mode = str(cfg.get("mode") or "auto")
    filter_candidates = cfg.get("filter_candidates")  # type: ignore[assignment]
    prep_page = cfg.get("prep_page")  # type: ignore[assignment]
    domain_value = cfg.get("domain")
    if not domain_value:
        parsed = urlparse(start_url)
        domain_value = parsed.netloc
    domain_norm = normalize_domain(str(domain_value)) if domain_value else ""
    if not domain_norm:
        raise RuntimeError(
            f"Unable to determine domain for site '{site_key}'. "
            "Set 'domain' or provide a start_url with a host."
        )

    return RuntimeConfig(
        site_key=site_key,
        domain=domain_norm,
        start_url=start_url,
        depth=depth,
        link_selection_hint=link_selection_hint,
        cleaning_hint=cleaning_hint,
        same_domain=same_domain,
        max_pages=max_pages,
        max_links_per_page=max_links_per_page,
        mode=mode,
        filter_candidates=filter_candidates,
        prep_page=prep_page,
    )


__all__ = [
    "SiteConfig",
    "RuntimeConfig",
    "load_site_configs",
    "get_site_config",
    "build_runtime_config",
    "normalize_domain",
]
