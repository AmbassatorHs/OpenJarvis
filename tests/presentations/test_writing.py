"""Tests for the writing stages and the copy check."""

from __future__ import annotations

import json

import pytest

from openjarvis.presentations.deck import (
    Note,
    Outline,
    PresentationError,
    Slide,
    SlidePlan,
    Source,
)
from openjarvis.presentations.llm import StageLLM
from openjarvis.presentations.research import take_notes
from openjarvis.presentations.writing import (
    copied_runs,
    copies_source,
    drop_copied,
    plan_outline,
    review_deck,
    slide_copied_runs,
    write_slide,
)

MARKER = "ZXQ-RAW-MARKER"


class RecordingLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts: list[str] = []
        self.budgets: list[int | None] = []

    def ask_json(self, stage, system, user, *, thinking_budget=None, validate=None):
        """Like StageLLM: a reply that fails ``validate`` is retried once."""
        problem = "no reply"
        for _ in range(2):
            self.prompts.append(system + "\n" + user)
            self.budgets.append(thinking_budget)
            reply = self.replies.pop(0)
            if validate is None:
                return reply
            try:
                return validate(reply)
            except (ValueError, PresentationError) as exc:
                problem = str(exc)
        raise PresentationError(f"The {stage} step failed: {problem}")


class FakeEngine:
    def __init__(self, replies):
        self.replies = [json.dumps(r) for r in replies]
        self.calls = 0

    def generate(self, messages, **kwargs):
        self.calls += 1
        return {"content": self.replies.pop(0), "finish_reason": "stop"}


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
    assert out.language == "en"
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
            RecordingLLM([{**good, "slides": []}] * 2),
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
        write_slide(RecordingLLM([_slide_json(bullets=5)] * 2), _outline(), 0, [])


def test_review_wrong_count_keeps_input():
    slides = [Slide("A", ["a"], "n", ["t"]), Slide("B", ["b"], "n", ["t"])]
    reply = {"slides": [_slide_json()]}
    assert review_deck(RecordingLLM([reply] * 2), _outline(), slides) == slides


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
    llm = RecordingLLM([{"slides": "x"}] * 2)
    assert review_deck(llm, _outline(), slides) == slides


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
    llm = RecordingLLM(
        [outline_json, _slide_json(), _slide_json(), {"slides": [_slide_json()]}]
    )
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

    llm = RecordingLLM([{"slides": [_slide_json()]}])
    review_deck(llm, _outline(), [Slide("H", ["b"], "n", ["x"])])
    assert llm.budgets == [1500]


def test_write_slide_bad_reply_is_retried_by_stage_llm():
    bad = _slide_json(bullets=[])
    good = _slide_json(bullets=["Heat is trapped near the ground."])
    eng = FakeEngine([bad, good])
    slide = write_slide(StageLLM(eng, "m"), _outline(), 0, [Note("u", ["fact"])])
    assert slide.bullets == ["Heat is trapped near the ground."]
    assert eng.calls == 2


def test_write_slide_needs_a_bullet():
    llm = RecordingLLM([_slide_json(bullets=[" "])] * 2)
    with pytest.raises(PresentationError, match="slide step failed"):
        write_slide(llm, _outline(), 0, [])


def test_write_slide_string_image_terms_becomes_list():
    llm = RecordingLLM([_slide_json(image_terms="melting glacier")])
    slide = write_slide(llm, _outline(), 0, [])
    assert slide.image_terms == ["melting glacier"]


def test_plan_outline_empty_subtitle_defaults():
    reply = {
        "title": "T",
        "subtitle": "",
        "slides": [{"heading": "H", "purpose": "P"}],
        "closing": {"heading": "C", "purpose": "CP"},
    }
    out = plan_outline(RecordingLLM([reply]), "t", [], 1, None, None)
    assert out.subtitle == ""
    del reply["subtitle"]
    out = plan_outline(RecordingLLM([reply]), "t", [], 1, None, None)
    assert out.subtitle == ""


def test_plan_outline_bad_reply_retried():
    good = {
        "title": "T",
        "subtitle": "S",
        "slides": [{"heading": "H", "purpose": "P"}],
        "closing": {"heading": "C", "purpose": "CP"},
    }
    llm = RecordingLLM([{**good, "closing": "x"}, good])
    assert plan_outline(llm, "t", [], 1, None, None).closing == SlidePlan("C", "CP")
    assert len(llm.prompts) == 2


def test_prompts_ask_for_sentences_and_exempt_notes():
    llm = RecordingLLM([_slide_json(), {"slides": [_slide_json()]}])
    write_slide(llm, _outline(), 0, [])
    review_deck(llm, _outline(), [Slide("H", ["b"], "n", ["x"])])
    for prompt in llm.prompts:
        assert "60 words" in prompt
        assert "40 words" not in prompt
        assert "complete sentences" in prompt
        assert "not counted" in prompt


def test_review_keeps_old_notes_when_reviewed_notes_are_too_short():
    old_notes = "Heat stays near the ground. That warms the oceans too."
    slides = [
        Slide("A", ["a"], old_notes, ["t"]),
        Slide("B", ["b"], "First point here. Second point here.", ["t"]),
    ]
    reply = {
        "slides": [
            _slide_json(heading="A2", notes="Heat stays."),
            _slide_json(heading="B2", notes="New one. New two. New three."),
        ]
    }
    got = review_deck(RecordingLLM([reply]), _outline(), slides)
    assert [s.heading for s in got] == ["A2", "B2"]
    assert got[0].notes == old_notes
    assert got[1].notes == "New one. New two. New three."


SOURCE_TEXT = (
    "Scientists agree that the burning of fossil fuels is the main driver of "
    "the recent warming of the planet, and sea levels keep rising each year."
)


def test_copied_runs_returns_merged_matching_phrases():
    src = [Source("u", "t", SOURCE_TEXT)]
    text = (
        "We know that the burning of fossil fuels is the main driver of the "
        "recent change. Also, sea levels keep rising each year."
    )
    assert copied_runs(text, src) == [
        "that the burning of fossil fuels is the main driver of the recent"
    ]
    assert copies_source(text, src)
    assert copied_runs("Short text only.", src) == []
    assert not copies_source("Fossil fuels heat the planet a lot.", src)


def test_slide_copied_runs_checks_each_part_separately():
    src = [Source("u", "t", "alpha beta gamma delta epsilon zeta eta theta")]
    # The run only exists across the heading/bullet boundary: not a copy.
    slide = Slide("alpha beta gamma delta", ["epsilon zeta eta theta"], "n", [])
    assert slide_copied_runs(slide, src) == []
    slide = Slide("H", ["x alpha beta gamma delta epsilon zeta eta theta"], "n", [])
    assert slide_copied_runs(slide, src) == [
        "alpha beta gamma delta epsilon zeta eta theta"
    ]


def test_drop_copied_removes_offending_bullets_and_note_sentences():
    src = [Source("u", "t", SOURCE_TEXT)]
    copied = "The burning of fossil fuels is the main driver of the recent warming."
    slide = Slide(
        "Causes",
        [copied, "Cars and power plants release most of it."],
        "Start with a question. " + copied + " Then show the chart.",
        ["smokestack"],
    )
    got = drop_copied(slide, src)
    assert got.heading == "Causes"
    assert got.bullets == ["Cars and power plants release most of it."]
    assert got.notes == "Start with a question. Then show the chart."
    assert slide_copied_runs(got, src) == []


def test_drop_copied_keeps_heading_and_clean_notes_when_all_bullets_go():
    src = [Source("u", "t", SOURCE_TEXT)]
    copied = (
        "Sea levels keep rising each year, as the burning of fossil fuels is "
        "the main driver."
    )
    slide = Slide("Seas", [copied], "Explain it in plain words.", [])
    got = drop_copied(slide, src)
    assert got.heading == "Seas"
    assert got.bullets == []
    assert got.notes == "Explain it in plain words."


def test_rewrite_prompt_lists_phrases_to_avoid():
    llm = RecordingLLM([_slide_json()])
    write_slide(
        llm, _outline(), 0, [], rewrite=True, avoid=["the main driver of the recent"]
    )
    assert "too close to a source" in llm.prompts[0]
    assert '"the main driver of the recent"' in llm.prompts[0]


@pytest.mark.parametrize(
    ("given", "expected"), [("el", "el"), (" EL ", "el"), ("Greek", "en"), (3, "en")]
)
def test_plan_outline_language(given, expected):
    reply = {
        "title": "T",
        "subtitle": "S",
        "language": given,
        "slides": [{"heading": "H", "purpose": "P"}],
        "closing": {"heading": "C", "purpose": "CP"},
    }
    llm = RecordingLLM([reply])
    assert plan_outline(llm, "t", [], 1, None, None).language == expected
    assert '"language"' in llm.prompts[0]
