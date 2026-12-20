"""Tool that makes a finished LibreOffice presentation on a topic."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

from openjarvis.activity.store import (
    ActivityStore,
    get_activity_store,
    process_source,
)
from openjarvis.core.config import load_config
from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.engine._discovery import get_engine
from openjarvis.presentations import PresentationError
from openjarvis.presentations.pipeline import (
    DEFAULT_FOLDER,
    Result,
    make_presentation,
)
from openjarvis.tools._stubs import BaseTool, ToolSpec

logger = logging.getLogger(__name__)

_OUTPUT_DIR = DEFAULT_FOLDER
_NO_ENGINE = (
    "The language model isn't running, so I can't make the presentation right now."
)
_UNEXPECTED = "Something went wrong while making the presentation."


class _NoEngine(Exception):
    """The language model could not be reached."""


def _default_runner(topic: str, **kwargs: Any) -> Result:
    """Build the real model, search and picture helpers, then run the pipeline."""
    from openjarvis.presentations.llm import StageLLM
    from openjarvis.presentations.pictures import Commons
    from openjarvis.tools.web_search import WebSearchTool

    config = load_config()
    model = config.intelligence.default_model
    found = get_engine(config, model=model)
    if found is None:
        raise _NoEngine
    _, engine = found
    llm = StageLLM(engine, model, max_tokens=max(config.intelligence.max_tokens, 8192))

    def search(query: str) -> str:
        result = WebSearchTool().execute(query=query, max_results=5)
        return result.content if result.success else ""

    def fetch(url: str) -> str:
        return WebSearchTool._fetch_url(url, max_chars=6000)

    with Commons() as commons:
        return make_presentation(
            topic, llm=llm, search=search, fetch=fetch, commons=commons, **kwargs
        )


def _shown_path(path: Path) -> str:
    try:
        return f"Documents/Presentations/{path.relative_to(_OUTPUT_DIR).as_posix()}"
    except ValueError:
        return str(path)


def _slide_count(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    return None


@ToolRegistry.register("presentation_create")
class PresentationCreateTool(BaseTool):
    tool_id = "presentation_create"

    def __init__(
        self,
        *,
        runner: Callable[..., Result] | None = None,
        store: ActivityStore | None = None,
    ) -> None:
        self._runner = runner
        self._store = store

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.tool_id,
            description=(
                "Make a finished LibreOffice presentation on a topic: researches "
                "it, writes the slides and adds pictures. Takes a few minutes; "
                "tell the user that before calling."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "What the presentation is about.",
                    },
                    "slides": {
                        "type": "integer",
                        "description": "Number of content slides (default 8).",
                    },
                    "audience": {
                        "type": "string",
                        "description": "Who it is for, e.g. 'school class'.",
                    },
                    "notes": {
                        "type": "string",
                        "description": "Extra wishes from the user (focus, tone).",
                    },
                },
                "required": ["topic"],
            },
            category="documents",
            timeout_seconds=1800,
        )

    def _fail(self, content: str) -> ToolResult:
        return ToolResult(tool_name=self.tool_id, success=False, content=content)

    def execute(self, **params: Any) -> ToolResult:
        topic = str(params.get("topic") or "").strip()
        if not topic:
            return self._fail("Tell me what the presentation should be about.")
        kwargs: dict[str, Any] = {}
        slides = _slide_count(params.get("slides"))
        if slides is not None:
            kwargs["slides"] = slides
        for key in ("audience", "notes"):
            value = str(params.get(key) or "").strip()
            if value:
                kwargs[key] = value

        store: ActivityStore | None = None
        task = None
        try:
            store = self._store or get_activity_store()
            task = store.start_task(
                f"Presentation: {topic}",
                subtitle="Research / writing",
                source=process_source(),
            )
        except Exception:  # noqa: BLE001
            logger.warning("No dashboard task for the presentation", exc_info=True)

        def progress(percent: int, step: str) -> None:
            if store is not None and task is not None:
                store.update_task(task.id, progress=percent, step=step)

        def finish(status: str, summary: str) -> None:
            if store is None or task is None:
                return
            try:
                store.update_task(task.id, status=status, summary=summary)
            except Exception:  # noqa: BLE001
                logger.debug("could not close dashboard task", exc_info=True)

        runner = self._runner or _default_runner
        try:
            result = runner(topic, progress=progress, **kwargs)
        except _NoEngine:
            finish("failed", _NO_ENGINE)
            return self._fail(_NO_ENGINE)
        except PresentationError as exc:
            finish("failed", str(exc))
            return self._fail(str(exc))
        except Exception:  # noqa: BLE001
            logger.exception("presentation_create failed")
            finish("failed", _UNEXPECTED)
            return self._fail(_UNEXPECTED)

        message = (
            f'Your presentation "{result.title}" is ready: '
            f"{result.slide_count} content slides, {result.pictures} with pictures. "
            f"Saved as {_shown_path(result.path)}."
        )
        finish("completed", message)
        return ToolResult(
            tool_name=self.tool_id,
            success=True,
            content=message,
            metadata={"path": str(result.path)},
        )
