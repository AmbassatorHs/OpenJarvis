"""Tests for the pipeline, with fakes for every dependency."""

from __future__ import annotations

import json

import pytest

from openjarvis.presentations import pipeline
from openjarvis.presentations.deck import (
    Note,
    Outline,
    Picture,
    PresentationError,
    Slide,
    SlidePlan,
    Source,
)

COPIED = "one two three four five six seven eight nine ten"


def _outline(n):
    return Outline(
        "Warming",
        "Why",
        [SlidePlan(f"S{i}", "p") for i in range(n)],
        SlidePlan("End", "act"),
        language="el",
    )


def _slide(heading="H", bullets=("a",), notes="n"):
    return Slide(heading, list(bullets), notes, ["term"])


@pytest.fixture
def fakes(monkeypatch):
    state = {
        "rewrites": [],
        "avoid": [],
        "writes": [],
        "queries": 0,
        "outline_n": None,
    }

    def queries(llm, topic, audience, notes):
        return ["q"]

    def notes_fn(llm, topic, source, avoid=None):
        return Note(source.url, ["point"])

    def outline_fn(llm, topic, notes, slides, audience, extra):
        state["outline_n"] = slides
        return _outline(slides)

    def write(llm, outline, index, notes, *, rewrite=False, avoid=None):
        if rewrite:
            state["rewrites"].append(index)
            state["avoid"].append(avoid)
            return _slide("Rewritten", ["fresh"], "fresh")
        state["writes"].append(index)
        if index == 0:
            return _slide("Copy", [COPIED])
        return _slide(f"H{index}")

    monkeypatch.setattr(pipeline, "propose_queries", queries)
    monkeypatch.setattr(pipeline, "take_notes", notes_fn)
    monkeypatch.setattr(pipeline, "plan_outline", outline_fn)
    monkeypatch.setattr(pipeline, "write_slide", write)
    monkeypatch.setattr(pipeline, "review_deck", lambda llm, o, s: s)

    def picture(llm, commons, slide, dest, language="en"):
        state.setdefault("languages", []).append(language)
        return Picture(str(dest / "x.jpg"), "credit")

    monkeypatch.setattr(pipeline, "choose_picture", picture)
    monkeypatch.setattr(
        pipeline,
        "gather_sources",
        lambda q, s, f: [Source("http://a.org/x", "A", COPIED + " more words")],
    )
    return state


def _run(tmp_path, builds, progress=None, **kw):
    def build(spec, out, work):
        builds.append((spec, out, work))
        return out

    return pipeline.make_presentation(
        "global warming",
        llm=object(),
        search=lambda q: "",
        fetch=lambda u: "",
        commons=object(),
        build=build,
        folder=tmp_path,
        progress=progress or (lambda p, s: None),
        **kw,
    )


def test_full_run_with_fakes(tmp_path, fakes):
    builds, seen = [], []
    result = _run(tmp_path, builds, lambda p, s: seen.append(p), slides=5)
    spec, out, work = builds[0]
    assert result.path == out and out.suffix == ".odp"
    assert len(spec["slides"]) == 5
    assert result.slide_count == 5 and result.pictures == 6
    assert work == tmp_path / ".Warming-files" and work.is_dir()
    assert fakes["languages"] == ["el"] * 6
    assert seen == sorted(seen) and seen[-1] == 100


def test_review_failure_keeps_written_slides(tmp_path, fakes, monkeypatch):
    def boom(llm, outline, slides):
        raise PresentationError("The review step failed: the model ran out of room")

    monkeypatch.setattr(pipeline, "review_deck", boom)
    builds = []
    result = _run(tmp_path, builds, lambda p, s: None, slides=3)
    assert len(builds[0][0]["slides"]) == 3
    assert result.slide_count == 3


def test_slides_clamped(tmp_path, fakes):
    _run(tmp_path, [], slides=99)
    assert fakes["outline_n"] == 15
    _run(tmp_path, [], slides=1)
    assert fakes["outline_n"] == 3


def test_flagged_slide_rewritten_once(tmp_path, fakes):
    builds = []
    _run(tmp_path, builds, slides=4)
    assert fakes["rewrites"] == [0]
    assert fakes["avoid"] == [[COPIED]]
    assert builds[0][0]["slides"][0]["heading"] == "Rewritten"


def test_still_flagged_after_rewrite_drops_copied_lines(tmp_path, fakes, monkeypatch):
    original = pipeline.write_slide

    def write(llm, outline, index, notes, *, rewrite=False, avoid=None):
        if rewrite:
            return _slide(
                "Again", [COPIED, "Clean line."], f"Fine start. {COPIED}. Fine end."
            )
        return original(llm, outline, index, notes)

    monkeypatch.setattr(pipeline, "write_slide", write)
    builds = []
    _run(tmp_path, builds, slides=3)
    first = builds[0][0]["slides"][0]
    assert first["heading"] == "Again"
    assert first["bullets"] == ["Clean line."]
    assert first["notes"] == "Fine start. Fine end."


def test_copied_note_points_reasked_then_dropped(tmp_path, fakes, monkeypatch):
    asked = []

    def notes_fn(llm, topic, source, avoid=None):
        asked.append(avoid)
        if avoid is None:
            return Note(source.url, [COPIED, "own words"])
        return Note(source.url, [COPIED + " again", "better words"])

    monkeypatch.setattr(pipeline, "take_notes", notes_fn)
    seen = []
    original = pipeline.plan_outline

    def outline_fn(llm, topic, notes, slides, audience, extra):
        seen.extend(notes)
        return original(llm, topic, notes, slides, audience, extra)

    monkeypatch.setattr(pipeline, "plan_outline", outline_fn)
    _run(tmp_path, [], slides=3)
    assert asked == [None, [COPIED]]
    assert [n.points for n in seen] == [["better words"]]


def test_no_sources_stops_before_writing(tmp_path, fakes, monkeypatch):
    monkeypatch.setattr(pipeline, "gather_sources", lambda q, s, f: [])
    builds = []
    with pytest.raises(PresentationError, match="couldn't find anything"):
        _run(tmp_path, builds)
    assert fakes["writes"] == [] and builds == []


def test_failed_notes_skipped_then_error(tmp_path, fakes, monkeypatch):
    def bad(llm, topic, source):
        raise PresentationError("bad")

    monkeypatch.setattr(pipeline, "take_notes", bad)
    with pytest.raises(PresentationError, match="couldn't find anything"):
        _run(tmp_path, [])


def test_output_path_greek_and_collision(tmp_path):
    p = pipeline.output_path("Υπερθέρμανση του πλανήτη", tmp_path)
    assert p.name == "Υπερθέρμανση του πλανήτη.odp"
    p.write_text("x")
    assert pipeline.output_path("Υπερθέρμανση του πλανήτη", tmp_path).name.endswith(
        " (2).odp"
    )
    assert "/" not in pipeline.output_path("a/b:c", tmp_path).name
    assert pipeline.output_path("", tmp_path).name == "Presentation.odp"


def test_pictures_failing_still_builds(tmp_path, fakes, monkeypatch):
    monkeypatch.setattr(pipeline, "choose_picture", lambda *a, **k: None)
    builds = []
    result = _run(tmp_path, builds)
    assert builds and result.pictures == 0


def test_progress_errors_do_not_crash(tmp_path, fakes):
    def boom(p, s):
        raise RuntimeError("x")

    assert _run(tmp_path, [], boom).slide_count == 8


def test_collision_uses_matching_work_folder(tmp_path, fakes):
    (tmp_path / "Warming.odp").write_text("x")
    builds = []
    _run(tmp_path, builds)
    assert builds[0][2] == tmp_path / ".Warming (2)-files"


def test_rewrite_failure_keeps_reviewed_slide(tmp_path, fakes, monkeypatch):
    original = pipeline.write_slide

    def write(llm, outline, index, notes, *, rewrite=False, **kw):
        if rewrite:
            raise PresentationError("The slide step failed: no bullets")
        return original(llm, outline, index, notes)

    monkeypatch.setattr(pipeline, "write_slide", write)
    builds = []
    _run(tmp_path, builds, slides=3)
    assert builds[0][0]["slides"][0]["heading"] == "Copy"


def test_content_slide_failure_fails_the_deck(tmp_path, fakes, monkeypatch):
    def write(llm, outline, index, notes, *, rewrite=False, **kw):
        raise PresentationError("The slide step failed: no bullets")

    monkeypatch.setattr(pipeline, "write_slide", write)
    builds = []
    with pytest.raises(PresentationError, match="slide step failed"):
        _run(tmp_path, builds, slides=3)
    assert builds == []


def test_only_sources_with_notes_are_listed(tmp_path, fakes, monkeypatch):
    monkeypatch.setattr(
        pipeline,
        "gather_sources",
        lambda q, s, f: [
            Source("https://a.org/x", "Kept", "text"),
            Source("https://b.org/y", "Failed", "text"),
        ],
    )

    def notes_fn(llm, topic, source, avoid=None):
        if "b.org" in source.url:
            raise PresentationError("The notes step failed: no 'points' list")
        return Note(source.url, ["point"])

    monkeypatch.setattr(pipeline, "take_notes", notes_fn)
    builds = []
    _run(tmp_path, builds, slides=3)
    assert builds[0][0]["sources"] == ["Kept — a.org"]


def test_sources_and_notes_saved_in_work_folder(tmp_path, fakes):
    builds = []
    _run(tmp_path, builds, slides=3)
    work = builds[0][2]
    sources = json.loads((work / "sources.json").read_text(encoding="utf-8"))
    notes = json.loads((work / "notes.json").read_text(encoding="utf-8"))
    assert sources == [
        {"url": "http://a.org/x", "title": "A", "text": COPIED + " more words"}
    ]
    assert notes == [{"source_url": "http://a.org/x", "points": ["point"]}]


def test_sources_and_notes_saved_even_if_writing_fails(tmp_path, fakes, monkeypatch):
    def write(llm, outline, index, notes, *, rewrite=False, avoid=None):
        raise PresentationError("The slide step failed: no bullets")

    monkeypatch.setattr(pipeline, "write_slide", write)
    with pytest.raises(PresentationError):
        _run(tmp_path, [], slides=3)
    assert (tmp_path / ".Warming-files" / "notes.json").is_file()


class Clock:
    def __init__(self, step):
        self.now = 0.0
        self.step = step

    def __call__(self):
        self.now += self.step
        return self.now


def test_deadline_stops_a_run_that_takes_too_long(tmp_path, fakes):
    builds = []
    with pytest.raises(PresentationError, match="It took too long"):
        _run(tmp_path, builds, slides=3, clock=Clock(120.0))
    assert builds == []


def test_deadline_not_hit_by_a_normal_run(tmp_path, fakes):
    builds = []
    _run(tmp_path, builds, slides=3, clock=Clock(1.0))
    assert builds


def test_commons_breaker_stops_after_three_unreachable_slides(
    tmp_path, fakes, monkeypatch
):
    class Offline:
        unreachable = True

    calls = []

    def picture(llm, commons, slide, dest, language="en"):
        calls.append(slide.heading)
        return None

    monkeypatch.setattr(pipeline, "choose_picture", picture)
    result = pipeline.make_presentation(
        "global warming",
        slides=6,
        llm=object(),
        search=lambda q: "",
        fetch=lambda u: "",
        commons=Offline(),
        build=lambda spec, out, work: out,
        folder=tmp_path,
    )
    assert len(calls) == 3
    assert result.pictures == 0
