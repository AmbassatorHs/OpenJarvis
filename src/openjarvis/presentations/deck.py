"""Data model for a generated presentation and the spec the builder reads."""

from __future__ import annotations

from dataclasses import dataclass, replace
from urllib.parse import urlparse

MAX_BULLETS = 4
MAX_WORDS = 40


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
        """Return a copy with at most 4 bullets and 40 words in total."""
        kept: list[str] = []
        budget = MAX_WORDS
        for bullet in self.bullets[:MAX_BULLETS]:
            words = bullet.split()
            if budget <= 0:
                break
            words = words[:budget]
            budget -= len(words)
            if words:
                kept.append(" ".join(words))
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
            "sources": [_source_line(s) for s in self.sources],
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


def _source_line(source: Source) -> str:
    domain = urlparse(source.url).netloc.removeprefix("www.")
    return f"{source.title} — {domain}"
