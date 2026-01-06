from __future__ import annotations

from typing import Any, Literal

import requests
from playwright.sync_api import sync_playwright

WaitUntil = Literal["commit", "domcontentloaded", "load", "networkidle"]


def fetch_static_html(url: str, timeout: int = 30) -> str:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/123.0 Safari/537.36"
        )
    }
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    return resp.text


def fetch_dynamic_html(
    url: str,
    timeout: int = 30,
    wait_until: WaitUntil = "networkidle",
    prep_page: Any | None = None,
) -> str:
    """
    Use Playwright (Chromium) to render JS and return final HTML.
    Requires: `playwright install chromium` run once.
    """
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(
            user_agent=(
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/123.0 Safari/537.36"
            )
        )
        page.goto(url, wait_until=wait_until, timeout=timeout * 1000)
        if prep_page:
            prep_page(page)
        html = page.content()
        browser.close()
    return html


__all__ = ["fetch_static_html", "fetch_dynamic_html", "WaitUntil"]
