"""Approval that only the user can give.

``ToolSpec.requires_confirmation`` is answered by whatever callback the caller
installed, and several callers (``jarvis ask``, managed agents) install one that
always says yes. Tools with ``requires_user_approval`` need more: the executor
only accepts an answer from a :class:`UserConfirmation`, which wraps a function
that really asks a person.

Inside :meth:`UserConfirmation.request` (one user request, such as "delete the
old report"), the user's first yes also covers the rest of that request, so
the follow-up commands it takes run without asking again. The next request
asks again.

An answer that is neither yes nor no is a :class:`UserReply`. It never
approves anything: the question is asked once more, or, when the request can be
reworded (``ApprovalRequest.revise``), the user's words become the change.
"""

from __future__ import annotations

import logging
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Iterator, Optional

from openjarvis.core.types import ToolResult

logger = logging.getLogger(__name__)

# Added to the first question of a request, so the user knows what yes means.
COVERS_REST = " If you say yes, I'll do the rest of this request without asking again."

# Asked once when the answer was empty or neither a yes nor a no.
ASK_AGAIN = "Sorry, I didn't catch that. Yes or no?"

# Ends a question whose text the user may also change.
CHANGE_HINT = "Yes, no, or what should I change?"


@dataclass(frozen=True, slots=True)
class UserReply:
    """What the user said instead of a plain yes or no. Always falsy, so code
    that only checks ``if approved`` can never take it for a yes."""

    text: str
    # It said no as well ("no, the other one").
    refused: bool = False

    def __bool__(self) -> bool:
        return False


@dataclass(slots=True)
class ApprovalRequest:
    """What to ask the user, and the action to run if they say yes."""

    question: str
    run: Callable[[], ToolResult]
    # Ask even when the user already said yes earlier in this request, and
    # don't let this yes cover anything else (e.g. each SMS to a real person).
    always_ask: bool = False
    # Builds a new request from what the user wants changed. Must not act.
    revise: Optional[Callable[[str], "ApprovalRequest"]] = None


class UserConfirmation:
    """A confirmation callback backed by a real question to the user.

    ``ask_user`` must put the question to a person and return True only for a
    clear yes, and may return a :class:`UserReply` for other words. ``confirm``
    optionally answers ordinary ``requires_confirmation`` prompts differently
    (for example, automatically); it is never used for tools that need the
    user's own approval. ``on_preapproved`` is told about each action that runs
    on an earlier yes, so the user can still see it. ``accepts_changes``: the
    user can answer in words, not only approve or deny.
    """

    def __init__(
        self,
        ask_user: Callable[[str], bool | UserReply],
        *,
        confirm: Optional[Callable[[str], bool]] = None,
        on_preapproved: Optional[Callable[[str], None]] = None,
        accepts_changes: bool = False,
    ) -> None:
        self._ask_user = ask_user
        self._confirm = confirm
        self._on_preapproved = on_preapproved
        self._accepts_changes = accepts_changes
        # Agents may run tool calls in parallel; ask one question at a time.
        self._lock = threading.Lock()
        self._in_request = False
        self._request_approved = False

    @contextmanager
    def request(self) -> Iterator[None]:
        """Scope one user request: its first yes covers the rest of it.

        Only a yes from ``ask_user`` counts; an automatic ``confirm`` never
        approves a request. Callers that never open a request ask every time.
        """
        with self._lock:
            self._in_request, self._request_approved = True, False
        try:
            yield
        finally:
            with self._lock:
                self._in_request, self._request_approved = False, False

    def __call__(self, prompt: str) -> bool:
        if self._confirm is not None:
            return self._confirm(prompt)
        return self.ask_user(prompt) is True

    def _ask(self, question: str, revisable: bool) -> bool | UserReply:
        """Ask, and once more if the answer was unclear. Then it is a no."""
        for attempt in (question, ASK_AGAIN):
            answer = self._ask_user(attempt)
            if not isinstance(answer, UserReply):
                return answer is True
            if revisable and answer.text:
                return answer
            if answer.refused:
                return False
        return False

    def ask_user(
        self, question: str, *, always_ask: bool = False, revisable: bool = False
    ) -> bool | UserReply:
        """True only for a clear yes. A ``UserReply`` (falsy) carries the change
        the user asked for, and is only returned when ``revisable``."""
        if not self._accepts_changes:
            question = question.replace(CHANGE_HINT, "OK?")
        with self._lock:
            if always_ask:
                return self._ask(question, revisable)
            if self._in_request and self._request_approved:
                logger.info("Approved earlier in this request: %s", question)
                if self._on_preapproved is not None:
                    try:
                        self._on_preapproved(question)
                    except Exception:  # noqa: BLE001 - display only
                        logger.debug("on_preapproved failed", exc_info=True)
                return True
            if self._in_request:
                question = question.rstrip() + COVERS_REST
            answer = self._ask(question, revisable)
            if answer is True and self._in_request:
                self._request_approved = True
            return answer


def ask_in_terminal(question: str) -> bool:
    """Ask on the terminal; without one nobody can answer, so deny."""
    import click

    if not sys.stdin.isatty():
        return False
    try:
        return click.confirm(f"\n{question}", default=False, err=True)
    except click.Abort:
        return False


__all__ = [
    "ASK_AGAIN",
    "CHANGE_HINT",
    "COVERS_REST",
    "ApprovalRequest",
    "UserConfirmation",
    "UserReply",
    "ask_in_terminal",
]
