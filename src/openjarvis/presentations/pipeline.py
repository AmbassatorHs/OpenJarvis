"""The staged pipeline from a topic to a finished .odp file."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from openjarvis.presentations.builder import build_odp
from openjarvis.presentations.deck import (
    Deck,
    Note,
    PresentationError,
    Slide,
)
from openjarvis.presentations.llm import StageLLM
from openjarvis.presentations.pictures import Commons, choose_picture
from openjarvis.presentations.research import (
    gather_sources,
    propose_queries,
    take_notes,
)
from openjarvis.presentations.writing import (
    copies_source,
    plan_outline,
    review_deck,
    write_slide,
)

__all__ = ["Result", "make_presentation", "output_path"]

logger = logging.getLogger(__name__)

DEFAULT_FOLDER = Path.home() / "Documents" / "Presentations"
MIN_SLIDES, MAX_SLIDES = 3, 15
_NOTHING_FOUND = (
    "I couldn't find anything on the web about that, so I didn't make a deck."
)
_UNSAFE = re.compile(r"[^\w\s-]|_", re.UNICODE)


@dataclass
class Result:
    """What was made."""

    path: Path
    title: str
    slide_count: int
    pictures: int


def output_path(title: str, folder: Path) -> Path:
    """Pick a free, filename-safe ``<Title>.odp`` path in ``folder``."""
    clean = " ".join(_UNSAFE.sub("", title).split())[:60].strip() or "Presentation"
    path = folder / f"{clean}.odp"
    n = 2
    while path.exists():
        path = folder / f"{clean} ({n}).odp"
        n += 1
    return path


def _slide_text(slide: Slide) -> str:
    return "\n".join([slide.heading, *slide.bullets, slide.notes])


def make_presentation(
    topic: str,
    *,
    slides: int = 8,
    audience: str | None = None,
    notes: str | None = None,
    llm: StageLLM,
    search: Callable[[str], str],
    fetch: Callable[[str], str],
    commons: Commons,
    build: Callable[[dict, Path, Path], Path] = build_odp,
    folder: Path = DEFAULT_FOLDER,
    progress: Callable[[int, str], None] = lambda p, s: None,
) -> Result:
    """Research ``topic``, write the slides, add pictures and build the file."""
    slides = max(MIN_SLIDES, min(MAX_SLIDES, slides))

    def report(percent: int, step: str) -> None:
        try:
            progress(percent, step)
        except Exception:  # noqa: BLE001
            logger.debug("progress callback failed", exc_info=True)

    report(5, "Planning the research")
    queries = propose_queries(llm, topic, audience, notes)

    report(15, f"Reading about {topic}")
    sources = gather_sources(queries, search, fetch)
    if not sources:
        raise PresentationError(_NOTHING_FOUND)

    report(30, "Taking notes")
    taken: list[Note] = []
    for source in sources:
        try:
            taken.append(take_notes(llm, topic, source))
        except PresentationError as exc:
            logger.warning("Skipping source %s: %s", source.url, exc)
    if not taken:
        raise PresentationError(_NOTHING_FOUND)

    report(40, "Planning the story")
    outline = plan_outline(llm, topic, taken, slides, audience, notes)

    total = len(outline.slides) + 1
    written: list[Slide] = []
    for i in range(total):
        report(40 + 30 * i // total, f"Writing slide {i + 1} of {total}")
        written.append(write_slide(llm, outline, i, taken))

    report(75, "Reviewing the deck")
    try:
        written = review_deck(llm, outline, written)
    except PresentationError as exc:
        logger.warning("Review failed, keeping the slides as written: %s", exc)

    report(80, "Checking the wording is my own")
    for i, slide in enumerate(written):
        if copies_source(_slide_text(slide), sources):
            logger.info("Slide %d is too close to a source; rewriting", i + 1)
            try:
                slide = write_slide(llm, outline, i, taken, rewrite=True)
            except PresentationError as exc:
                logger.warning("Rewrite of slide %d failed, keeping it: %s", i + 1, exc)
            if copies_source(_slide_text(slide), sources):
                logger.warning("Slide %d still close to a source after rewrite", i + 1)
            written[i] = slide

    title = outline.title.strip() or topic
    out = output_path(title, folder)
    work_dir = folder / f".{out.stem}-files"
    work_dir.mkdir(parents=True, exist_ok=True)

    for i, slide in enumerate(written):
        report(80 + 12 * i // total, f"Finding a picture for slide {i + 1}")
        picture = choose_picture(llm, commons, slide, work_dir)
        written[i] = replace(slide, picture=picture)

    deck = Deck(
        title=title,
        subtitle=outline.subtitle,
        slides=written[:-1],
        closing=written[-1],
        sources=list(sources),
        sources_heading=outline.sources_heading,
    )
    report(95, "Building the presentation")
    path = build(deck.to_build_spec(), out, work_dir)

    report(100, "Done")
    return Result(
        path=Path(path),
        title=title,
        slide_count=len(written),
        pictures=sum(1 for s in written if s.picture),
    )
