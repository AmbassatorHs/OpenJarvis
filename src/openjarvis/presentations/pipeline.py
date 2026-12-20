"""The staged pipeline from a topic to a finished .odp file."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from openjarvis.presentations.builder import build_odp
from openjarvis.presentations.deck import (
    Deck,
    Note,
    Outline,
    PresentationError,
    Slide,
    Source,
)
from openjarvis.presentations.llm import StageLLM
from openjarvis.presentations.pictures import Commons, choose_picture
from openjarvis.presentations.research import (
    gather_sources,
    propose_queries,
    take_notes,
)
from openjarvis.presentations.writing import (
    copied_runs,
    drop_copied,
    plan_outline,
    review_deck,
    slide_copied_runs,
    write_slide,
)

__all__ = ["Result", "make_presentation", "output_path"]

logger = logging.getLogger(__name__)

DEFAULT_FOLDER = Path.home() / "Documents" / "Presentations"
MIN_SLIDES, MAX_SLIDES = 3, 15
DEADLINE_SECONDS = 25 * 60
COMMONS_BREAKER = 3  # unreachable picture lookups in a row before giving up
_TOO_LONG = (
    "It took too long to make the presentation, so I stopped after {minutes} minutes."
)
_NOTHING_FOUND = (
    "I couldn't find anything on the web about that, so I didn't make a deck."
)
_UNSAFE = re.compile(r"[^\w\s-]|_", re.UNICODE)


@dataclass
class Result:
    """What was made."""

    path: Path
    title: str
    slide_count: int  # content slides, not counting title, closing and sources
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


def _note_runs(note: Note, source: Source) -> list[str]:
    runs = [r for point in note.points for r in copied_runs(point, [source])]
    return list(dict.fromkeys(runs))


def _own_notes(llm: StageLLM, topic: str, source: Source) -> Note | None:
    """Notes on one source with no phrase copied from it (None if unusable).

    Notes that copy a run of words are asked for once more with the copied
    phrases named; points that still copy are dropped.
    """
    try:
        note = take_notes(llm, topic, source)
    except PresentationError as exc:
        logger.warning("Skipping source %s: %s", source.url, exc)
        return None
    runs = _note_runs(note, source)
    if not runs:
        return note
    logger.info("Notes on %s copy the page; asking again", source.url)
    try:
        note = take_notes(llm, topic, source, avoid=runs)
    except PresentationError as exc:
        logger.warning("Retaking notes on %s failed: %s", source.url, exc)
    points = [p for p in note.points if not copied_runs(p, [source])]
    return Note(note.source_url, points) if points else None


def _own_words(
    llm: StageLLM,
    outline: Outline,
    index: int,
    slide: Slide,
    notes: list[Note],
    sources: list[Source],
) -> Slide:
    """Rewrite a slide that copies a source; drop lines that still copy."""
    runs = slide_copied_runs(slide, sources)
    if not runs:
        return slide
    logger.info("Slide %d is too close to a source; rewriting", index + 1)
    try:
        slide = write_slide(llm, outline, index, notes, rewrite=True, avoid=runs)
    except PresentationError as exc:
        logger.warning("Rewrite of slide %d failed, keeping it: %s", index + 1, exc)
    if slide_copied_runs(slide, sources):
        logger.warning("Slide %d still copies a source; dropping lines", index + 1)
        slide = drop_copied(slide, sources)
    return slide


def _save_research(work_dir: Path, sources: list[Source], notes: list[Note]) -> None:
    """Keep the sources and notes next to the deck, to diagnose a run later."""
    for name, items in (("sources.json", sources), ("notes.json", notes)):
        try:
            (work_dir / name).write_text(
                json.dumps([asdict(i) for i in items], ensure_ascii=False, indent=1),
                encoding="utf-8",
            )
        except OSError as exc:
            logger.warning("Could not save %s: %s", name, exc)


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
    deadline: float = DEADLINE_SECONDS,
    clock: Callable[[], float] = time.monotonic,
) -> Result:
    """Research ``topic``, write the slides, add pictures and build the file.

    Stops with PresentationError once ``deadline`` seconds have passed (checked
    between steps).
    """
    slides = max(MIN_SLIDES, min(MAX_SLIDES, slides))
    started = clock()

    def report(percent: int, step: str) -> None:
        if percent < 100 and clock() - started > deadline:
            raise PresentationError(_TOO_LONG.format(minutes=round(deadline / 60)))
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

    taken: list[Note] = []
    for n, source in enumerate(sources):
        report(30 + 10 * n // len(sources), f"Taking notes ({n + 1} of {len(sources)})")
        note = _own_notes(llm, topic, source)
        if note is not None:
            taken.append(note)
    if not taken:
        raise PresentationError(_NOTHING_FOUND)
    used = {n.source_url for n in taken}

    report(40, "Planning the story")
    outline = plan_outline(llm, topic, taken, slides, audience, notes)

    title = outline.title.strip() or topic
    out = output_path(title, folder)
    work_dir = folder / f".{out.stem}-files"
    work_dir.mkdir(parents=True, exist_ok=True)
    _save_research(work_dir, sources, taken)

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

    for i, slide in enumerate(written):
        report(80, "Checking the wording is my own")
        written[i] = _own_words(llm, outline, i, slide, taken, sources)

    unreachable = 0
    for i, slide in enumerate(written):
        report(80 + 12 * i // total, f"Finding a picture for slide {i + 1}")
        if unreachable >= COMMONS_BREAKER:
            continue  # Commons is down: the rest of the slides stay text-only
        picture = choose_picture(
            llm, commons, slide, work_dir, language=outline.language
        )
        written[i] = replace(slide, picture=picture)
        unreachable = unreachable + 1 if getattr(commons, "unreachable", False) else 0
        if unreachable == COMMONS_BREAKER:
            logger.warning("Wikimedia Commons is unreachable; no more pictures")

    deck = Deck(
        title=title,
        subtitle=outline.subtitle,
        slides=written[:-1],
        closing=written[-1],
        sources=[s for s in sources if s.url in used],
        sources_heading=outline.sources_heading,
    )
    report(95, "Building the presentation")
    path = build(deck.to_build_spec(), out, work_dir)

    report(100, "Done")
    return Result(
        path=Path(path),
        title=title,
        slide_count=len(written) - 1,
        pictures=sum(1 for s in written if s.picture),
    )
