"""Data model for a generated presentation and the spec the builder reads."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from urllib.parse import urlparse

MAX_BULLETS = 4
MAX_WORDS = 60
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")


def domain(url: str) -> str:
    """The site of a URL without a leading www., e.g. ``nasa.gov``."""
    return urlparse(url).netloc.lower().removeprefix("www.")


def sentences(text: str) -> list[str]:
    """Split text into sentences at ., !, ? or … followed by a space."""
    return [s for s in (p.strip() for p in _SENTENCE_END.split(text.strip())) if s]


class PresentationError(Exception):
    """Raised when a presentation cannot be researched, written or built."""


@dataclass
class Source:
    """A web page used as research material."""

    url: str
    title: str
    text: str


@dataclass
class Note:
    """Key points taken from one source."""

    source_url: str
    points: list[str]


@dataclass
class SlidePlan:
    """What a slide is for, before it is written."""

    heading: str
    purpose: str


@dataclass
class Outline:
    """The planned shape of the deck."""

    title: str
    subtitle: str
    slides: list[SlidePlan]
    closing: SlidePlan
    sources_heading: str = "Sources"
    language: str = "en"  # ISO 639-1 code of the slide text


@dataclass
class Picture:
    """A downloaded image and its credit line."""

    path: str
    credit: str


@dataclass
class Slide:
    """One written slide."""

    heading: str
    bullets: list[str]
    notes: str
    image_terms: list[str]
    picture: Picture | None = None

    def trimmed(self) -> Slide:
        """Return a copy with at most 4 bullets and 60 words on the slide.

        Whole trailing sentences are dropped; a sentence is only cut in the
        middle when it alone is longer than the whole budget. Speaker notes
        are not counted.
        """
        kept: list[str] = []
        budget = MAX_WORDS
        for bullet in self.bullets[:MAX_BULLETS]:
            parts: list[str] = []
            for sentence in sentences(bullet):
                words = sentence.split()
                if len(words) > budget:
                    if not kept and not parts:
                        parts.append(" ".join(words[:budget]).rstrip(",;:") + "…")
                        budget = 0
                    break
                parts.append(sentence)
                budget -= len(words)
            if parts:
                kept.append(" ".join(parts))
            if len(parts) < len(sentences(bullet)) or budget <= 0:
                break
        return replace(self, bullets=kept)


@dataclass
class Deck:
    """A finished, written presentation."""

    title: str
    subtitle: str
    slides: list[Slide]
    closing: Slide
    sources: list[Source]
    sources_heading: str = "Sources"

    def to_build_spec(self) -> dict:
        """Return the JSON-ready spec the LibreOffice builder script reads."""
        return {
            "title": self.title,
            "subtitle": self.subtitle,
            "slides": [_slide_spec(s) for s in self.slides],
            "closing": _slide_spec(self.closing),
            "sources": _source_lines(self.sources),
            "sources_heading": self.sources_heading,
        }


def _slide_spec(slide: Slide) -> dict:
    slide = slide.trimmed()
    picture = (
        {"path": slide.picture.path, "credit": slide.picture.credit}
        if slide.picture
        else None
    )
    return {
        "heading": slide.heading,
        "bullets": slide.bullets,
        "notes": slide.notes,
        "picture": picture,
    }


def _source_lines(sources: list[Source]) -> list[str]:
    """One line per site: ``<title> — <domain>`` (the first page's title)."""
    lines: dict[str, str] = {}
    for source in sources:
        site = domain(source.url)
        title = source.title.strip()
        key = site or title
        if not key or key in lines:
            continue
        if not site or title in ("", site):
            lines[key] = title or site
        else:
            lines[key] = f"{title} — {site}"
    return list(lines.values())
