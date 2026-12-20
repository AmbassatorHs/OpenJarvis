"""Finding web sources and turning them into the model's own notes.

Raw page text is only ever passed to ``take_notes``; later stages see notes.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from openjarvis.presentations.deck import Note, Source

__all__ = ["gather_sources", "parse_search_results", "propose_queries", "take_notes"]

MAX_TEXT = 6000
MIN_PAGE = 500
QUERIES_THINKING = 400
NOTES_THINKING = 600
_BLOCK = re.compile(
    r"###\s*(?P<title>.*?)\n\s*Source:\s*(?P<url>\S+)\s*\n\s*Summary:\s*(?P<text>.*)",
    re.DOTALL,
)


def parse_search_results(content: str) -> list[Source]:
    """Parse web_search output blocks into Sources."""
    sources: list[Source] = []
    for block in content.split("\n\n---\n\n"):
        match = _BLOCK.search(block.strip())
        if match:
            sources.append(
                Source(
                    url=match["url"].strip(),
                    title=match["title"].strip(),
                    text=match["text"].strip(),
                )
            )
    return sources


def gather_sources(
    queries: list[str],
    search: Callable[[str], str],
    fetch: Callable[[str], str],
    *,
    max_sources: int = 6,
) -> list[Source]:
    """Search, dedupe by URL, and swap snippets for fetched page text."""
    found: list[Source] = []
    seen: set[str] = set()
    for query in queries:
        if len(found) >= max_sources:
            break
        try:
            results = parse_search_results(search(query))
        except Exception:  # noqa: BLE001
            continue
        for src in results:
            if src.url in seen or len(found) >= max_sources:
                continue
            seen.add(src.url)
            try:
                page = fetch(src.url) or ""
            except Exception:  # noqa: BLE001
                page = ""
            text = page if len(page) >= MIN_PAGE else src.text
            found.append(Source(src.url, src.title, text[:MAX_TEXT]))
    return found


def _string_list(key: str) -> Callable[[Any], list[str]]:
    """A validator returning ``data[key]`` as a non-empty list of strings."""

    def validate(data: Any) -> list[str]:
        value = data.get(key) if isinstance(data, dict) else None
        if not isinstance(value, list):
            raise ValueError(f"no '{key}' list")
        items = [v.strip() for v in value if isinstance(v, str) and v.strip()]
        if not items:
            raise ValueError(f"an empty '{key}' list")
        return items

    return validate


def propose_queries(
    llm: Any, topic: str, audience: str | None, notes: str | None
) -> list[str]:
    """Ask the model for 3-5 web search queries that cover the topic."""
    system = (
        "You plan research for a presentation. Think about which sub-topics a "
        "good talk on this subject must cover (background, causes or mechanism, "
        "evidence or numbers, consequences, solutions or outlook) and write "
        "search queries that would find reliable pages on them. Write queries "
        "in English unless the topic is mainly about a non-English subject.\n"
        'Reply with JSON only: {"queries": ["...", "..."]} with 3 to 5 queries.'
    )
    user = f"Topic: {topic}\nAudience: {audience or 'general'}\n" + (
        f"Extra wishes: {notes}\n" if notes else ""
    )
    queries = llm.ask_json(
        "queries",
        system,
        user,
        thinking_budget=QUERIES_THINKING,
        validate=_string_list("queries"),
    )
    return queries[:5]


def take_notes(
    llm: Any, topic: str, source: Source, avoid: list[str] | None = None
) -> Note:
    """Read one source and write down the relevant facts in the model's words.

    ``avoid`` lists phrases an earlier attempt copied from the page.
    """
    system = (
        "You are a researcher taking notes for a presentation. Read the page and "
        "write down only the facts relevant to the topic, each as one short "
        "sentence in YOUR OWN words. No quotes, no copied phrases, no opinions "
        "of the page's author presented as facts. Keep numbers, dates and names "
        "exact. Skip anything off-topic, adverts and navigation text. Write "
        "3 to 8 points.\n"
        'Reply with JSON only: {"points": ["...", "..."]}'
    )
    if avoid:
        system += (
            "\nYour last notes copied phrases from the page. Do not use these "
            "phrases: " + "; ".join(f'"{phrase}"' for phrase in avoid[:10])
        )
    user = f"Topic: {topic}\n\nPage title: {source.title}\n\nPage text:\n{source.text}"
    points = llm.ask_json(
        "notes",
        system,
        user,
        thinking_budget=NOTES_THINKING,
        validate=_string_list("points"),
    )
    return Note(source.url, points)
