"""What Jarvis does with each thing the user says during a Discord call.

Kept free of Discord and asyncio so the rules are easy to test:
commands must start with the wake word, "<wake word>" alone opens a short
window for a command without it, and so does the end of each reply, so the
user can keep talking back and forth. A pending tool confirmation takes the
next utterance as its yes/no answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Optional

from openjarvis.cli._voice_chat import (
    _HUSH_PHRASES,
    _words,
    is_stop_phrase,
    match_wake_word,
    spoken_confirmation,
)

# After "Jarvis" alone, or after Jarvis finishes a reply, speech that starts
# within this many seconds is taken as a command even without the wake word.
FOLLOW_UP_SECONDS = 10.0

# How alike a misheard name must be to count as the wake word. Whisper writes
# "Darvis" (0.83) and "Darvish" (0.77) for "Jarvis"; "Davis" and "Paris" score
# 0.73. Only one user is ever listened to on a call, so a rare false match costs
# little. Names under five letters are too easy to confuse and must be exact.
_ALIKE = 0.75
_MIN_ALIKE_LETTERS = 5
_FIRST_WORDS = re.compile(
    r"^\W*(?:(?:hey|hi|ok|okay)\W+)?(\w+)\W*((\w*)\W*(.*))$",
    re.IGNORECASE | re.DOTALL,
)

IGNORE = "ignore"  # not addressed to Jarvis: resume anything paused
WAKE = "wake"  # wake word alone: answer "Yes?"
HUSH = "hush"  # stop talking, do nothing else
HANG_UP = "hang_up"
COMMAND = "command"


@dataclass(frozen=True)
class Decision:
    kind: str
    text: str = ""


def _after_wake_word(heard: str, wake_word: str) -> Optional[str]:
    """What follows the wake word, also when it was slightly misheard."""
    exact = match_wake_word(heard, wake_word)
    if exact is not None:
        return exact
    name = wake_word.strip().lower()
    start = _FIRST_WORDS.match(heard)
    if start is None or len(name) < _MIN_ALIKE_LETTERS:
        return None

    def alike(word: str) -> bool:
        return (
            len(word) >= _MIN_ALIKE_LETTERS
            and SequenceMatcher(None, word.lower(), name).ratio() >= _ALIKE
        )

    first, after_first, second, after_second = start.groups()
    if alike(first):
        return after_first.strip()
    if second and alike(first + second):  # "Darv is"
        return after_second.strip()
    return None


class CallConversation:
    def __init__(
        self, wake_word: str = "Jarvis", follow_up_seconds: float = FOLLOW_UP_SECONDS
    ) -> None:
        self.wake_word = wake_word
        self.follow_up_seconds = max(0.0, follow_up_seconds)
        self._follow_up_until = 0.0

    def open_follow_up(self, now: float) -> None:
        """Jarvis just finished speaking: the user may answer without the wake word."""
        self._follow_up_until = now + self.follow_up_seconds

    def decide(self, heard: str, now: float) -> Decision:
        """``now`` is when the user started speaking, not when we heard it."""
        heard = heard.strip()
        if not heard:
            return Decision(IGNORE)
        command = _after_wake_word(heard, self.wake_word)
        if command is None:
            if now < self._follow_up_until:
                command = heard
            else:
                return Decision(IGNORE)
        self._follow_up_until = 0.0
        if command == "":
            self.open_follow_up(now)
            return Decision(WAKE)
        return self._classify(command)

    def add(self, decision: Decision, heard: str) -> Decision:
        """Take in what the user said after a pause in the middle of a request."""
        again = _after_wake_word(heard, self.wake_word)
        more = heard.strip() if again is None else again
        if not more:
            return decision
        rest = self._classify(more)
        if rest.kind != COMMAND and (again is not None or decision.kind == WAKE):
            self._follow_up_until = 0.0
            return rest  # "Jarvis, email Maria... Jarvis, stop"
        self._follow_up_until = 0.0
        return Decision(COMMAND, f"{decision.text} {more}".strip())

    @staticmethod
    def _classify(command: str) -> Decision:
        if is_stop_phrase(command):
            return Decision(HANG_UP)
        if " ".join(_words(command)) in _HUSH_PHRASES:
            return Decision(HUSH)
        return Decision(COMMAND, command)


_MARKDOWN = [
    (re.compile(r"```.*?```", re.DOTALL), " "),
    (re.compile(r"`([^`]*)`"), r"\1"),
    (re.compile(r"!?\[([^\]]*)\]\([^)]*\)"), r"\1"),
    (re.compile(r"^\s{0,3}#{1,6}\s*", re.MULTILINE), ""),
    (re.compile(r"^\s*[-*+]\s+", re.MULTILINE), ""),
    (re.compile(r"[*_~]{1,3}"), ""),
    (re.compile(r"https?://\S+"), "the link"),
]


def speakable(text: str) -> str:
    """Strip markdown so the reply reads naturally out loud."""
    for pattern, replacement in _MARKDOWN:
        text = pattern.sub(replacement, text)
    return re.sub(r"\s+", " ", text).strip()


def confirmation_speech(prompt: str) -> str:
    """Same as hands-free chat: a tool's arguments are not read out."""
    return spoken_confirmation(prompt)


# Tools come first in this note on purpose: calls run without the model's
# thinking pass, and a note that only asked for a short answer made it reply
# "Let me check your calendar" and stop without ever calling the tool.
VOICE_CALL_NOTE = (
    "[Live voice call. If the request needs a tool (calendar, email, web, "
    "files, PC), call it now, in this turn; never just say you will. After "
    "that, give the answer in one to three short spoken sentences, no "
    "markdown, lists or links.] "
)


def voice_query(command: str) -> str:
    return VOICE_CALL_NOTE + command
