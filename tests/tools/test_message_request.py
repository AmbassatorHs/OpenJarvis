"""Which requests are "message someone", and which of them say email."""

from __future__ import annotations

import json

import pytest

from openjarvis.discord_voice.conversation import voice_query
from openjarvis.tools.message_request import (
    asks_to_message,
    current_user_request,
    one_message_each,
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
