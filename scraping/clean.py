from __future__ import annotations

import textwrap
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from scraping.llm import get_llm


class CleaningState(TypedDict):
    url: str
    raw_text: str
    cleaning_hint: str
    cleaned_text: str


def build_cleaning_prompt(url: str, raw: str, cleaning_hint: str) -> str:
    prompt = f"""
    You are a text-cleaning assistant.

    The content below was scraped from:
    {url}

    {cleaning_hint}

    General requirements:
    - Remove navigation menus, headers, footers, login/register prompts,
      cookie banners, ads, "back to top", account/profile links,
      and any unrelated boilerplate.
    - Remove duplicated or obviously broken lines.
    - Keep only the coherent human-readable main content of the page.
    - Preserve the original wording of the remaining text as much as possible.
      Do NOT summarize, translate, or heavily rewrite.
    - Output plain text, with paragraphs separated by blank lines.
    - The final output should be a clean, readable version of the main content.

    Raw scraped text:
    \"\"\"{raw}\"\"\"
    """
    return textwrap.dedent(prompt).strip()


def clean_text_node(state: CleaningState) -> CleaningState:
    url = state["url"]
    raw = state["raw_text"]
    cleaning_hint = state["cleaning_hint"]

    prompt = build_cleaning_prompt(url, raw, cleaning_hint)
    llm = get_llm()
    response = llm.invoke(prompt)
    cleaned = getattr(response, "content", str(response))

    return {
        "url": url,
        "raw_text": raw,
        "cleaning_hint": cleaning_hint,
        "cleaned_text": cleaned,
    }


def build_cleaning_graph():
    graph_builder = StateGraph(CleaningState)
    graph_builder.add_node("clean_text", clean_text_node)
    graph_builder.add_edge(START, "clean_text")
    graph_builder.add_edge("clean_text", END)
    return graph_builder.compile()


__all__ = [
    "CleaningState",
    "build_cleaning_prompt",
    "clean_text_node",
    "build_cleaning_graph",
]
