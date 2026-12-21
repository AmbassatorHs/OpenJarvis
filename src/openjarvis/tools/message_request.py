"""Recognise "message someone" requests in the user's own words.

Two decisions are too important to leave to a small model, and are taken from
what the user actually said: whether a request is clearly "message this person"
(then the model has to use ``message_person`` instead of asking what to write),
and whether the user asked for email (otherwise a message is always an SMS).
"""

from __future__ import annotations

import contextvars
import json
import re
from contextlib import contextmanager
from typing import Any, Iterator, Sequence

from openjarvis.core.types import Message, Role

MESSAGE_TOOL = "message_person"

_request: contextvars.ContextVar[str] = contextvars.ContextVar(
    "openjarvis_user_request", default=""
)
_opening: contextvars.ContextVar[str] = contextvars.ContextVar(
    "openjarvis_opening_request", default=""
)

# The note put in front of a spoken request for the model ("[Live voice …]").
_NOTE = re.compile(r"^\s*\[[^\]]*\]\s*")

_START = (
    r"^\W*(?:(?:hey|hi|ok|okay|jarvis|so|and|now|then|also|please|just)\W+)*"
    r"(?:(?:can|could|would|will) you\W+|i(?: want|'d like| need) you to\W+|"
    r"i(?: want| need|'d like) to\W+|go ahead and\W+)?(?:(?:please|just|also)\W+)*"
)
_NOT_ME = r"(?!(?:me|myself|us|you|yourself)\b)"
_KIND = r"(?:message|messages|text|sms|e-?mail|mail|dm|note)"
_MESSAGE = re.compile(
    _START
    + r"(?:"
    # send/write/drop (…) a message (…) to X
    + rf"(?:send|write|drop|shoot|compose)\s+(?:\S+\s+){{0,4}}?{_KIND}\W+"
    + rf"(?:\S+\s+){{0,2}}?(?:to|for)\s+{_NOT_ME}\+?\w"
    # send/write/drop X a message
    + rf"|(?:send|write|drop|shoot)\s+{_NOT_ME}(?!an?\b)(?:\S+\s+){{1,4}}?"
    + rf"an?\s+(?:\S+\s+){{0,2}}?{_KIND}\b"
    # text/message/email X, write to X
    + rf"|(?:text|message|sms|e-?mail|write to)\s+{_NOT_ME}\+?\w"
    # tell X that …, let X know
    + rf"|tell\s+{_NOT_ME}\w+(?:\s+\w\.?)?\s+(?:that|why|to|about|i|i'm|we|he|she)\b"
    + rf"|let\s+{_NOT_ME}(?:\S+\s+){{1,3}}?know\b"
    + r")",
    re.IGNORECASE,
)

# What follows is what the message says, not how to send it.
_CONTENT = re.compile(
    r"\b(?:that|saying|say|says|about|asking|ask|why|to (?:check|read|see|look)|"
    r"introducing)\b",
    re.IGNORECASE,
)
_EMAIL = re.compile(r"\be-?mails?\b|\b(?:by|via|through|per|a)\s+mail\b", re.IGNORECASE)
_BY_EMAIL = re.compile(r"\b(?:by|via|through|per)\s+e-?mail\W*$", re.IGNORECASE)


def _own_words(text: str) -> str:
    return _NOTE.sub("", text or "", count=1).strip()


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?…])\s+", _own_words(text)) if s.strip()]


def asks_to_message(text: str) -> bool:
    """True when the user clearly tells Jarvis to message somebody else."""
    return any(_MESSAGE.match(sentence) for sentence in _sentences(text))


def message_part(text: str) -> str:
    """The request from its "message X" sentence on, without a false start
    ("Can you improve? Send a message to Chris")."""
    sentences = _sentences(text)
    for i, sentence in enumerate(sentences):
        if _MESSAGE.match(sentence):
            return " ".join(sentences[i:])
    return _own_words(text)


def says_email(text: str) -> bool:
    """True when the user asked for email, not merely mentioned one."""
    for sentence in _sentences(text):
        if _EMAIL.search(_CONTENT.split(sentence, maxsplit=1)[0]):
            return True
        if _BY_EMAIL.search(sentence):
            return True
    return False


def one_message_each(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop repeats from one step: models sometimes call twice for one person,
    which would ask, and send, twice."""
    kept, seen = [], set()
    for call in calls:
        try:
            person = str(json.loads(call.get("arguments") or "{}").get("person", ""))
        except (ValueError, AttributeError):
            person = ""
        key = " ".join(person.casefold().split())
        if key not in seen:
            seen.add(key)
            kept.append(call)
    return kept


def opening_request(earlier: Sequence[Message]) -> str:
    """The "message X" request that Jarvis is still asking the user about.

    After "which number?" the user only says "the first one"; what the message
    is about was said before. "" when Jarvis's last reply was not a question.
    """
    for message in reversed(earlier):
        if message.role == Role.ASSISTANT:
            if not re.search(r"[?;\u037e]", message.text or ""):
                return ""
        elif message.role == Role.USER and asks_to_message(message.text or ""):
            return _own_words(message.text)
    return ""


_NO = re.compile(
    r"\b(?:no|not|don't|never|cancel|stop|forget|wait|what|who|when|where|why|how)\b",
    re.IGNORECASE,
)
_PICK = re.compile(
    r"^\W*(?:(?:it|is|it's|use|try|take|to|the|jarvis|please)\W+)*"
    r"(?:first|second|third|fourth|fifth|last|1st|2nd|3rd|yes|yeah|yep|sure)\b",
    re.IGNORECASE,
)


def picks_an_option(answer: str, earlier: Sequence[Message]) -> bool:
    """True when ``answer`` only settles Jarvis's question about a message:
    "the first one", a yes, or a name or number he had just listed."""
    answer = _own_words(answer)
    words = re.findall(r"\w+", answer.casefold())
    if not 0 < len(words) <= 8 or _NO.search(answer) or not opening_request(earlier):
        return False
    if _PICK.match(answer):
        return True
    asked = next(m.text for m in reversed(earlier) if m.role == Role.ASSISTANT)
    return set(words) <= set(re.findall(r"\w+", asked.casefold()))


@contextmanager
def user_request(text: str, opened_by: str = "") -> Iterator[None]:
    """Make the user's own words available to tools during one request.
    ``opened_by``: the earlier request that ``text`` answers a question about."""
    token = _request.set(_own_words(text))
    opening = _opening.set(_own_words(opened_by))
    try:
        yield
    finally:
        _opening.reset(opening)
        _request.reset(token)


def current_user_request() -> str:
    return _request.get()


def current_opening_request() -> str:
    return _opening.get()


__all__ = [
    "MESSAGE_TOOL",
    "asks_to_message",
    "current_opening_request",
    "current_user_request",
    "message_part",
    "one_message_each",
    "opening_request",
    "picks_an_option",
    "says_email",
    "user_request",
]
