"""Tests for StageLLM."""

from __future__ import annotations

import pytest

from openjarvis.engine.streaming import current_engine_sink, engine_text_sink
from openjarvis.presentations import PresentationError
from openjarvis.presentations.llm import StageLLM


class FakeEngine:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def generate(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        sink = current_engine_sink()
        if sink is not None:
            sink("leak")
        reply = self.replies.pop(0)
        if isinstance(reply, str):
            reply = {"content": reply, "finish_reason": "stop"}
        return reply


def test_sends_thinking_on():
    eng = FakeEngine(['{"a": 1}'])
    StageLLM(eng, "m").ask_json("plan", "sys", "usr")
    kwargs = eng.calls[0][1]
    assert kwargs["chat_template_kwargs"] == {"enable_thinking": True}
    assert kwargs["max_tokens"] == 8192
    assert kwargs["model"] == "m"


def test_thinking_budget_sent_when_given():
    eng = FakeEngine(['{"a": 1}'])
    StageLLM(eng, "m").ask_json("plan", "s", "u", thinking_budget=300)
    kwargs = eng.calls[0][1]
    assert kwargs["thinking_budget_tokens"] == 300
    assert kwargs["reasoning_budget_message"] == (
        "Okay, I have thought enough; now the answer."
    )
    assert kwargs["chat_template_kwargs"] == {"enable_thinking": True}


def test_no_thinking_budget_sends_neither_key():
    eng = FakeEngine(['{"a": 1}'])
    StageLLM(eng, "m").ask_json("plan", "s", "u")
    kwargs = eng.calls[0][1]
    assert "thinking_budget_tokens" not in kwargs
    assert "reasoning_budget_message" not in kwargs


def test_parses_json_inside_fences_and_after_think():
    eng = FakeEngine(['<think>x</think>\n```json\n{"a":1}\n```'])
    assert StageLLM(eng, "m").ask_json("plan", "s", "u") == {"a": 1}


def test_parses_list_amid_prose():
    eng = FakeEngine(["Here: [1, 2, 3] done"])
    assert StageLLM(eng, "m").ask_json("plan", "s", "u") == [1, 2, 3]


def test_retries_once_then_fails():
    eng = FakeEngine([{"content": "", "finish_reason": "length"}, "not json"])
    with pytest.raises(PresentationError, match="research"):
        StageLLM(eng, "m").ask_json("research", "s", "u")
    assert len(eng.calls) == 2
    assert "Reply with only the JSON." in eng.calls[1][0][-1].content


def test_retry_succeeds():
    eng = FakeEngine(["bad", '{"ok": true}'])
    assert StageLLM(eng, "m").ask_json("plan", "s", "u") == {"ok": True}


def test_length_finish_is_failure_even_with_content():
    eng = FakeEngine([{"content": '{"a": 1}', "finish_reason": "length"}, '{"a": 2}'])
    assert StageLLM(eng, "m").ask_json("plan", "s", "u") == {"a": 2}


def test_no_text_reaches_reply_sink():
    seen: list[str] = []
    eng = FakeEngine(['{"a": 1}'])
    with engine_text_sink(seen.append):
        StageLLM(eng, "m").ask_json("plan", "s", "u")
    assert seen == []


def test_validation_failure_retries_then_succeeds():
    eng = FakeEngine(['{"slides": []}', '{"slides": [1]}'])

    def validate(data):
        if not data["slides"]:
            raise ValueError("no slides")
        return len(data["slides"])

    got = StageLLM(eng, "m").ask_json("outline", "s", "u", validate=validate)
    assert got == 1
    assert len(eng.calls) == 2


def test_validation_failure_twice_names_stage():
    eng = FakeEngine(['{"a": 1}', '{"a": 2}'])

    def validate(data):
        raise PresentationError("gave no 'heading'")

    with pytest.raises(PresentationError, match="The slide step failed.*heading"):
        StageLLM(eng, "m").ask_json("slide", "s", "u", validate=validate)
    assert len(eng.calls) == 2
