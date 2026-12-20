"""Tests for the writing stages and the copy check."""

from __future__ import annotations

import pytest

from openjarvis.presentations.deck import (
    Note,
    Outline,
    PresentationError,
    Slide,
    SlidePlan,
    Source,
)
from openjarvis.presentations.research import take_notes
from openjarvis.presentations.writing import (
    copies_source,
    plan_outline,
    review_deck,
    write_slide,
)

MARKER = "ZXQ-RAW-MARKER"


class RecordingLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts: list[str] = []
        self.budgets: list[int | None] = []

    def ask_json(self, stage, system, user, *, thinking_budget=None):
        self.prompts.append(system + "\n" + user)
        self.budgets.append(thinking_budget)
        return self.replies.pop(0)


def _outline():
    return Outline(
        "Warming",
        "Why it matters",
        [SlidePlan("Causes", "Explain causes"), SlidePlan("Effects", "Show effects")],
        SlidePlan("What now", "Call to act"),
    )


def _slide_json(**kw):
    d = {
        "heading": "Causes",
        "bullets": ["a", "b"],
        "notes": "Some notes.",
        "image_terms": ["smokestack"],
    }
    d.update(kw)
    return d


def test_copies_source_detects_8_word_run():
    src = [Source("u", "t", "The quick brown fox jumps over the lazy dog today.")]
    assert copies_source("Look: THE quick, brown fox jumps over the lazy!", src)
    assert not copies_source("the quick brown fox jumps over the", src)


def test_copies_source_greek():
    text = "Η υπερθέρμανση του πλανήτη αυξάνει τη στάθμη της θάλασσας κάθε χρόνο"
    src = [Source("u", "t", text)]
    assert copies_source(text.upper(), src)


def test_plan_outline_parses_and_defaults():
    llm = RecordingLLM(
        [
            {
                "title": "T",
                "subtitle": "S",
                "sources_heading": "Πηγές",
                "slides": [{"heading": "H1", "purpose": "P1"}],
                "closing": {"heading": "C", "purpose": "CP"},
            }
        ]
    )
    out = plan_outline(llm, "topic", [Note("u", ["x"])], 1, None, None)
    assert out.sources_heading == "Πηγές"
    assert out.slides == [SlidePlan("H1", "P1")]
    assert out.closing == SlidePlan("C", "CP")


def test_plan_outline_default_sources_heading_and_bad_shape():
    good = {
        "title": "T",
        "subtitle": "S",
        "slides": [{"heading": "H", "purpose": "P"}],
        "closing": {"heading": "C", "purpose": "CP"},
    }
    out = plan_outline(RecordingLLM([good]), "t", [Note("u", ["x"])], 1, None, None)
    assert out.sources_heading == "Sources"
    with pytest.raises(PresentationError, match="outline"):
        plan_outline(
            RecordingLLM([{**good, "slides": []}]),
            "t",
            [Note("u", ["x"])],
            1,
            None,
            None,
        )


def test_write_slide_parses_and_rewrite_note():
    llm = RecordingLLM([_slide_json(), _slide_json()])
    slide = write_slide(llm, _outline(), 0, [Note("u", ["fact"])])
    assert slide.heading == "Causes" and slide.bullets == ["a", "b"]
    assert slide.image_terms == ["smokestack"]
    write_slide(llm, _outline(), 0, [Note("u", ["fact"])], rewrite=True)
    assert "too close to a source" not in llm.prompts[0]
    assert "too close to a source" in llm.prompts[1]


def test_write_slide_closing_index_and_bad_shape():
    llm = RecordingLLM([_slide_json(heading="What now")])
    write_slide(llm, _outline(), 2, [])
    assert "Call to act" in llm.prompts[0]
    with pytest.raises(PresentationError, match="slide"):
        write_slide(RecordingLLM([_slide_json(bullets="x")]), _outline(), 0, [])


def test_review_wrong_count_keeps_input():
    slides = [Slide("A", ["a"], "n", ["t"]), Slide("B", ["b"], "n", ["t"])]
    reply = {"slides": [_slide_json()]}
    assert review_deck(RecordingLLM([reply]), _outline(), slides) == slides


def test_review_same_count_replaces_keeping_pictures():
    from openjarvis.presentations.deck import Picture

    pic = Picture("/p.png", "credit")
    slides = [Slide("A", ["a"], "n", ["t"], pic), Slide("B", ["b"], "n", ["t"])]
    reply = {"slides": [_slide_json(heading="A2"), _slide_json(heading="B2")]}
    got = review_deck(RecordingLLM([reply]), _outline(), slides)
    assert [s.heading for s in got] == ["A2", "B2"]
    assert got[0].picture == pic


def test_review_bad_shape_keeps_input():
    slides = [Slide("A", ["a"], "n", ["t"])]
    assert review_deck(RecordingLLM([{"slides": "x"}]), _outline(), slides) == slides


def test_outline_and_slides_never_see_raw_text():
    src = Source("https://a.example", "A", f"{MARKER} lots of raw page text")
    notes_llm = RecordingLLM([{"points": ["own words fact"]}])
    note = take_notes(notes_llm, "topic", src)
    assert MARKER in notes_llm.prompts[0]

    outline_json = {
        "title": "T",
        "subtitle": "S",
        "slides": [{"heading": "Causes", "purpose": "p"}],
        "closing": {"heading": "C", "purpose": "cp"},
    }
    llm = RecordingLLM([outline_json, _slide_json(), _slide_json(), {"slides": []}])
    outline = plan_outline(llm, "topic", [note], 1, "students", "short")
    slide = write_slide(llm, outline, 0, [note])
    write_slide(llm, outline, 1, [note])
    review_deck(llm, outline, [slide])
    assert len(llm.prompts) == 4
    assert all(MARKER not in p for p in llm.prompts)


def test_stage_thinking_budgets():
    outline_reply = {
        "title": "T",
        "subtitle": "S",
        "sources_heading": "Sources",
        "slides": [{"heading": "H1", "purpose": "P1"}],
        "closing": {"heading": "C", "purpose": "PC"},
    }
    llm = RecordingLLM([outline_reply])
    plan_outline(llm, "t", [], 1, None, None)
    assert llm.budgets == [2000]

    llm = RecordingLLM([_slide_json()])
    write_slide(llm, _outline(), 0, [])
    assert llm.budgets == [1000]

    llm = RecordingLLM([{"slides": []}])
    review_deck(llm, _outline(), [Slide("H", ["b"], "n", ["x"])])
    assert llm.budgets == [1500]
