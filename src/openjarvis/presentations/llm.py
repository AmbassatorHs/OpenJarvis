"""One thinking model call that returns JSON; the base of every stage."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any, TypeVar

from openjarvis.core.types import Message, Role
from openjarvis.engine.streaming import engine_text_sink, muted_reply
from openjarvis.presentations.deck import PresentationError

__all__ = ["StageLLM"]

T = TypeVar("T")

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_BUDGET_MESSAGE = "Okay, I have thought enough; now the answer."
_RETRY_NOTE = "\n\nReply with only the JSON."


def _extract_json(text: str) -> Any:
    """Parse the JSON in a model reply (fenced, or the outermost braces)."""
    text = _THINK.sub("", text)
    text = text.split("</think>")[-1].strip()
    candidates = []
    fence = _FENCE.search(text)
    if fence:
        candidates.append(fence.group(1).strip())
    candidates.append(text)
    for cand in candidates:
        try:
            return json.loads(cand)
        except ValueError:
            pass
        starts = [i for i in (cand.find("{"), cand.find("[")) if i != -1]
        if not starts:
            continue
        start = min(starts)
        end = max(cand.rfind("}"), cand.rfind("]"))
        if end > start:
            try:
                return json.loads(cand[start : end + 1])
            except ValueError:
                pass
    raise ValueError("no JSON found in the reply")


class StageLLM:
    """Runs one thinking call and returns its parsed JSON answer."""

    def __init__(self, engine: Any, model: str, max_tokens: int = 8192) -> None:
        self._engine = engine
        self._model = model
        self._max_tokens = max_tokens

    def ask_json(
        self,
        stage: str,
        system: str,
        user: str,
        *,
        thinking_budget: int | None = None,
        validate: Callable[[Any], T] | None = None,
    ) -> Any:
        """Ask once, retry once on a bad reply, else raise PresentationError.

        ``thinking_budget`` caps the thinking tokens for this call; ``None``
        leaves thinking uncapped. ``validate`` turns the parsed JSON into the
        stage's result; a ValueError or PresentationError from it counts as a
        bad reply, so the call is retried once like unparseable JSON.
        """
        extra: dict[str, Any] = {}
        if thinking_budget is not None:
            extra = {
                "thinking_budget_tokens": thinking_budget,
                "reasoning_budget_message": _BUDGET_MESSAGE,
            }
        problem = "no reply"
        for attempt in range(2):
            prompt = user if attempt == 0 else user + _RETRY_NOTE
            messages = [
                Message(role=Role.SYSTEM, content=system),
                Message(role=Role.USER, content=prompt),
            ]
            try:
                with engine_text_sink(None), muted_reply():
                    result = self._engine.generate(
                        messages,
                        model=self._model,
                        temperature=0.6,
                        max_tokens=self._max_tokens,
                        chat_template_kwargs={"enable_thinking": True},
                        **extra,
                    )
            except Exception as exc:  # noqa: BLE001
                problem = f"the model call errored ({exc})"
                continue
            content = (result.get("content") or "").strip()
            if result.get("finish_reason") == "length":
                problem = "the model ran out of room"
                continue
            if not content:
                problem = "the model gave an empty reply"
                continue
            try:
                data = _extract_json(content)
                return validate(data) if validate is not None else data
            except (ValueError, PresentationError) as exc:
                problem = str(exc)
        raise PresentationError(f"The {stage} step failed: {problem}")
