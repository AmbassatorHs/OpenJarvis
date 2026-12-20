"""Planning and writing slides from notes, plus the copy check.

These stages never see raw page text, only the model's own notes.
"""

from __future__ import annotations

import logging
import re
from dataclasses import replace
from typing import Any

from openjarvis.presentations.deck import (
    MAX_BULLETS,
    MAX_WORDS,
    Note,
    Outline,
    PresentationError,
    Slide,
    SlidePlan,
    Source,
    sentences,
)

__all__ = ["copies_source", "plan_outline", "review_deck", "write_slide"]

logger = logging.getLogger(__name__)

OUTLINE_THINKING = 2000
SLIDE_THINKING = 1000
REVIEW_THINKING = 1500
_NON_WORD = re.compile(r"[^\w\s]|_", re.UNICODE)
_SLIDE_LIMIT = (
    f"At most {MAX_BULLETS} bullets and at most {MAX_WORDS} words on the slide "
    "in total."
)
_NOTES_RULE = (
    "The speaker notes are 2 to 4 full sentences the presenter can say aloud, "
    "adding the explanation the slide leaves out; they are not counted in the "
    "slide word limit."
)
_LANG = (
    "Write all slide text, headings and notes in the same language as the "
    "topic request. Exception: image_terms are always English."
)


def _words(text: str) -> list[str]:
    return _NON_WORD.sub(" ", text.lower()).split()


def copies_source(text: str, sources: list[Source], run: int = 8) -> bool:
    """True if text shares a run of ``run`` words with any source."""
    words = _words(text)
    if len(words) < run:
        return False
    grams = {tuple(words[i : i + run]) for i in range(len(words) - run + 1)}
    for src in sources:
        sw = _words(src.text)
        for i in range(len(sw) - run + 1):
            if tuple(sw[i : i + run]) in grams:
                return True
    return False


def _notes_text(notes: list[Note]) -> str:
    return "\n".join(f"- {p}" for n in notes for p in n.points) or "(no notes)"


def _plan(data: Any) -> SlidePlan:
    if not isinstance(data, dict):
        raise ValueError("a malformed slide plan")
    heading, purpose = data.get("heading"), data.get("purpose")
    if not isinstance(heading, str) or not heading.strip():
        raise ValueError("a slide plan without a heading")
    if not isinstance(purpose, str):
        raise ValueError("a slide plan without a purpose")
    return SlidePlan(heading.strip(), purpose.strip())


def _text(data: dict, key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"no '{key}'")
    return value.strip()


def _optional_text(data: dict, key: str, default: str) -> str:
    value = data.get(key)
    return value.strip() if isinstance(value, str) and value.strip() else default


def _outline(data: Any) -> Outline:
    """Validate an outline reply (raises ValueError when it is unusable)."""
    if not isinstance(data, dict):
        raise ValueError("a malformed outline")
    raw = data.get("slides")
    if not isinstance(raw, list) or not raw:
        raise ValueError("no slides")
    return Outline(
        title=_text(data, "title"),
        subtitle=_optional_text(data, "subtitle", ""),
        slides=[_plan(p) for p in raw],
        closing=_plan(data.get("closing")),
        sources_heading=_optional_text(data, "sources_heading", "Sources"),
    )


def plan_outline(
    llm: Any,
    topic: str,
    notes: list[Note],
    slides: int,
    audience: str | None,
    extra: str | None,
) -> Outline:
    """Plan the story of the deck from the notes."""
    system = (
        "You are a presentation designer planning the story of a talk before "
        "any slide is written. Decide what the audience should understand at "
        "the end, then order the points so each slide builds on the last. "
        "Rules: exactly one main point per slide; no two slides cover the same "
        "ground; each slide's purpose is one line saying what it must make the "
        "audience understand and how it leads to the next slide; the closing "
        "slide fits the audience (a takeaway, a call to act, or a "
        "recommendation, not just 'thank you'). Work only from the notes given; "
        f"{_LANG} Also give the word for 'Sources' in that language.\n"
        'Reply with JSON only: {"title": "...", "subtitle": "...", '
        '"sources_heading": "Sources", "slides": [{"heading": "...", '
        '"purpose": "..."}], "closing": {"heading": "...", "purpose": "..."}} '
        f"with exactly {slides} entries in slides."
    )
    user = (
        f"Topic: {topic}\nAudience: {audience or 'general'}\n"
        + (f"Extra wishes: {extra}\n" if extra else "")
        + f"Number of content slides: {slides}\n\nResearch notes:\n"
        + _notes_text(notes)
    )
    return llm.ask_json(
        "outline", system, user, thinking_budget=OUTLINE_THINKING, validate=_outline
    )


def _outline_text(outline: Outline) -> str:
    lines = [f"Deck title: {outline.title}", f"Subtitle: {outline.subtitle}"]
    for i, p in enumerate(outline.slides, 1):
        lines.append(f"{i}. {p.heading} - {p.purpose}")
    lines.append(f"Closing: {outline.closing.heading} - {outline.closing.purpose}")
    return "\n".join(lines)


def _string_list(data: dict, key: str) -> list[str]:
    value = data.get(key)
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError(f"a bad '{key}' list")
    return [v.strip() for v in value if v.strip()]


def _slide(data: Any) -> Slide:
    """Validate a slide reply (raises ValueError when it is unusable)."""
    if not isinstance(data, dict):
        raise ValueError("a malformed slide")
    bullets = _string_list(data, "bullets")
    if not bullets:
        raise ValueError("no bullets")
    return Slide(
        heading=_text(data, "heading"),
        bullets=bullets,
        notes=_text(data, "notes"),
        image_terms=_string_list(data, "image_terms"),
    )


def write_slide(
    llm: Any,
    outline: Outline,
    index: int,
    notes: list[Note],
    *,
    rewrite: bool = False,
) -> Slide:
    """Write one slide (index == len(outline.slides) is the closing slide)."""
    plan = outline.closing if index >= len(outline.slides) else outline.slides[index]
    system = (
        "You write one slide of a presentation for an audience, working from "
        "the research notes and the planned story. Pick only the notes this "
        "slide needs. The slide text is 2 to 4 complete sentences in your own "
        "words that explain the point, not keyword fragments: either one "
        "sentence per bullet, or one short paragraph as a single bullet. "
        f"{_SLIDE_LIMIT} Do not repeat what earlier slides cover. "
        f"{_NOTES_RULE} Give 2 or 3 image_terms: "
        "concrete things a photo could show (e.g. 'glacier melting'), never "
        f"abstract ideas. {_LANG}\n"
        'Reply with JSON only: {"heading": "...", "bullets": ["..."], '
        '"notes": "...", "image_terms": ["..."]}'
    )
    if rewrite:
        system += (
            "\nSome lines were too close to a source. Rewrite every line in "
            "your own words."
        )
    user = (
        f"The planned deck:\n{_outline_text(outline)}\n\n"
        f"Write slide {index + 1}: heading '{plan.heading}'. "
        f"Purpose: {plan.purpose}\n\nResearch notes:\n{_notes_text(notes)}"
    )
    return llm.ask_json(
        "slide", system, user, thinking_budget=SLIDE_THINKING, validate=_slide
    )


def review_deck(llm: Any, outline: Outline, slides: list[Slide]) -> list[Slide]:
    """Fix repetition and gaps across slides; keep the input if the reply is off."""
    system = (
        "You are reviewing a finished set of slides as an editor. Fix "
        "repetition between slides, gaps in the story, and anything unclear, "
        "keeping each slide's role in the plan. Keep the slide text as 2 to 4 "
        f"complete sentences. {_SLIDE_LIMIT} {_NOTES_RULE} Return the "
        "same number of slides in the same order. Keep the language. "
        'Reply with JSON only: {"slides": [{"heading": "...", "bullets": '
        '["..."], "notes": "...", "image_terms": ["..."]}]}'
    )
    parts = []
    for i, s in enumerate(slides, 1):
        parts.append(
            f"Slide {i}: {s.heading}\n"
            + "\n".join(f"- {b}" for b in s.bullets)
            + f"\nNotes: {s.notes}\nImage terms: {', '.join(s.image_terms)}"
        )
    user = f"The planned deck:\n{_outline_text(outline)}\n\n" + "\n\n".join(parts)

    def validate(data: Any) -> list[Slide]:
        raw = data.get("slides") if isinstance(data, dict) else None
        if not isinstance(raw, list) or len(raw) != len(slides):
            raise ValueError(f"not {len(slides)} slides back")
        return [_slide(r) for r in raw]

    try:
        fixed = llm.ask_json(
            "review", system, user, thinking_budget=REVIEW_THINKING, validate=validate
        )
    except PresentationError as exc:
        logger.warning("Review failed, keeping the slides as written: %s", exc)
        return slides
    return [_merge_review(new, old) for new, old in zip(fixed, slides)]


def _merge_review(new: Slide, old: Slide) -> Slide:
    """Take the reviewed slide, but keep the picture and full-length notes."""
    notes = new.notes if len(sentences(new.notes)) >= 2 else old.notes
    return replace(new, notes=notes, picture=old.picture)
