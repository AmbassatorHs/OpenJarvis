"""Which requests are "message someone", and which of them say email."""

from __future__ import annotations

import json

import pytest

from openjarvis.core.types import Message, Role
from openjarvis.discord_voice.conversation import voice_query
from openjarvis.tools.message_request import (
    asks_to_message,
    current_user_request,
    one_message_each,
    opening_request,
    picks_an_option,
    says_email,
    user_request,
)


@pytest.mark.parametrize(
    "text",
    [
        "send a message to Chris K",
        "Can you send a message to Chris K, introducing yourself?",
        # Straight from the call log of 2026-12-21.
        "can you improve? Send a message to Chris K Introducing yourself?",
        "can you send... Can you send an Improver message to Chris K, introducing "
        "yourself?",
        "can you send a message to Chris P, it reducing yourself?",
        "Jarvis, please text Maria that I'm late",
        "message Chris K",
        "Send Chris K a message",
        "send an SMS to +306912345678 saying I'm on my way",
        "tell Maria why I can't come on Friday",
        "let Anna know I'm on my way",
        "write to Chris and ask how he is",
        "write Chris a text",
        "email Maria why I can't make it on Friday",
        "could you drop Chris K a text",
    ],
)
def test_message_requests(text):
    assert asks_to_message(text)
    assert asks_to_message(voice_query(text))


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Tell me a joke",
        "tell me what Chris texted me",
        "Did I get any text messages today?",
        "Was the last text I sent delivered?",
        "What did Chris say in his message?",
        "Did you send the message to Chris?",
        "Who texted me?",
        "Read me the last message from Maria",
        "write a text file with milk and eggs",
        "let me know when it's done",
        "text me the address",
        "send me a message at five",
        "Don't send the message to Chris",
        "don't text Maria",
        "find the email from the bank",
        "How do I send a message to the server in Python?",
        "yes",
    ],
)
def test_other_requests(text):
    assert not asks_to_message(text)


@pytest.mark.parametrize(
    "text",
    [
        "email Maria why I can't make it",
        "send an email to Chris",
        "send Chris an e-mail",
        "message Chris by email",
        "send a message to Chris via mail",
    ],
)
def test_says_email(text):
    assert says_email(text)


@pytest.mark.parametrize(
    "text",
    [
        "send a message to Chris K",
        "text Chris that I got his email",
        "tell Maria to check her email",
        "send a message to Chris saying the email arrived",
        "text Chris about the email from the bank",
    ],
)
def test_does_not_say_email(text):
    assert not says_email(text)


def test_one_message_per_person_in_a_step():
    def call(**args):
        return {"name": "message_person", "arguments": json.dumps(args)}

    first, twin = call(person="Maria", about="x"), call(person="maria ", about="y")
    other = call(person="Chris K")
    assert one_message_each([first, twin, other]) == [first, other]


def test_user_request_is_scoped():
    assert current_user_request() == ""
    with user_request(voice_query("text Anna hi")):
        # The note for the model is not the user's words.
        assert current_user_request() == "text Anna hi"
    assert current_user_request() == ""


def _talk(*lines):
    roles = (Role.USER, Role.ASSISTANT)
    return [Message(role=roles[i % 2], content=t) for i, t in enumerate(lines)]


def test_an_answer_belongs_to_the_request_that_was_asked_about():
    ask = "send a message to Billy telling him that I want homework"
    assert opening_request(_talk(ask, "Which number?")) == ask
    assert opening_request(_talk("[Live voice] " + ask, "Which number?")) == ask
    # Two questions in a row.
    again = _talk(ask, "Which number?", "the mobile", "Which of the two?")
    assert opening_request(again) == ask


def test_a_finished_request_is_not_dragged_along():
    ask = "send a message to Billy telling him that I want homework"
    assert opening_request(_talk(ask, "Done, it is sent.")) == ""
    assert opening_request(_talk(ask, "Sent.", "tell me a joke", "Another?")) == ""
    assert opening_request(_talk("what's the weather", "Which city?")) == ""
    assert opening_request([]) == ""


@pytest.mark.parametrize(
    "answer, picks",
    [
        ("is the first one.", True),
        ("The second", True),
        ("use the last one please", True),
        ("Chris Papas", True),
        ("Papas.", True),
        ("+306900000002", True),
        ("yes", True),
        ("never mind", False),
        ("no", False),
        ("no, not the first one", False),
        ("what's the weather today?", False),
        ("who is Chris Papas?", False),
        ("", False),
    ],
)
def test_picks_an_option(answer, picks):
    asked = _talk(
        "text Chris hello", "Chris K (+306900000001) or Chris Papas (+306900000002)?"
    )
    assert picks_an_option(answer, asked) is picks
    assert not picks_an_option(answer, _talk("tell me a joke", "Another one?"))
