"""Tests for the presentation_create tool."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from openjarvis.activity.store import ActivityStore
from openjarvis.core.registry import ToolRegistry
from openjarvis.presentations import PresentationError
from openjarvis.presentations.pipeline import Result
from openjarvis.security.capabilities import canonical_tool_capabilities
from openjarvis.tools.presentation_tool import PresentationCreateTool


@pytest.fixture()
def store(tmp_path: Path) -> ActivityStore:
    return ActivityStore(tmp_path / "a.db")


def _only_task(store: ActivityStore):
    tasks = store.tasks()
    assert len(tasks) == 1
    return tasks[0]


def _result(tmp_path: Path) -> Result:
    folder = Path.home() / "Documents" / "Presentations"
    return Result(
        path=folder / "Global Warming.odp",
        title="Global Warming",
        slide_count=8,
        pictures=6,
    )


def test_spec() -> None:
    spec = PresentationCreateTool().spec
    assert spec.name == "presentation_create"
    assert spec.timeout_seconds == 1800
    assert not spec.requires_confirmation
    assert spec.parameters["required"] == ["topic"]
    assert spec.description.startswith("Make a finished LibreOffice presentation")


def test_success_reports_and_updates_dashboard(store, tmp_path) -> None:
    seen: dict = {}

    def runner(topic, **kw):
        seen.update(kw, topic=topic)
        kw["progress"](50, "Writing")
        return _result(tmp_path)

    tool = PresentationCreateTool(runner=runner, store=store)
    res = tool.execute(topic="global warming", slides="6", audience="kids")
    assert res.success
    assert res.content == (
        'Your presentation "Global Warming" is ready: 8 content slides, 6 with '
        "pictures. Saved as Documents/Presentations/Global Warming.odp."
    )
    assert seen["slides"] == 6 and seen["audience"] == "kids"
    task = _only_task(store)
    assert task.title == "Presentation: global warming"
    assert task.status == "completed"


def test_bad_slides_uses_default(store, tmp_path) -> None:
    seen: dict = {}

    def runner(topic, **kw):
        seen.update(kw)
        return _result(tmp_path)

    PresentationCreateTool(runner=runner, store=store).execute(topic="x", slides="lots")
    assert "slides" not in seen or seen["slides"] == 8


def test_failure_marks_task_failed(store) -> None:
    def runner(topic, **kw):
        raise PresentationError("I couldn't find anything.")

    res = PresentationCreateTool(runner=runner, store=store).execute(topic="x")
    assert not res.success
    assert res.content == "I couldn't find anything."
    assert _only_task(store).status == "failed"


def test_unexpected_error_is_contained(store) -> None:
    def runner(topic, **kw):
        raise RuntimeError("boom")

    res = PresentationCreateTool(runner=runner, store=store).execute(topic="x")
    assert not res.success
    assert "boom" not in res.content
    assert _only_task(store).status == "failed"


def test_empty_topic_starts_nothing(store) -> None:
    res = PresentationCreateTool(runner=lambda *a, **k: None, store=store).execute(
        topic="  "
    )
    assert not res.success
    assert store.tasks() == []


def test_path_outside_presentations_is_full(store) -> None:
    def runner(topic, **kw):
        return Result(Path("/tmp/x/Deck.odp"), "Deck", 5, 0)

    res = PresentationCreateTool(runner=runner, store=store).execute(topic="x")
    assert "Saved as /tmp/x/Deck.odp." in res.content


def test_engine_missing(store, monkeypatch) -> None:
    monkeypatch.setattr(
        "openjarvis.tools.presentation_tool.get_engine", lambda *a, **k: None
    )
    monkeypatch.setattr(
        "openjarvis.tools.presentation_tool.load_config",
        lambda: type(
            "C",
            (),
            {
                "intelligence": type(
                    "I", (), {"default_model": "m", "max_tokens": 4096}
                )()
            },
        )(),
    )
    res = PresentationCreateTool(store=store).execute(topic="x")
    assert not res.success
    assert "language model isn't running" in res.content
    assert _only_task(store).status == "failed"


def test_registered_and_capabilities() -> None:
    from openjarvis.tools import presentation_tool

    # The registry fixture clears entries, while Python caches imported modules.
    if not ToolRegistry.contains("presentation_create"):
        importlib.reload(presentation_tool)
    assert ToolRegistry.contains("presentation_create")
    caps = canonical_tool_capabilities(PresentationCreateTool())
    assert "file:write" in caps and "network:fetch" in caps
    assert "system:admin" not in caps


def test_dashboard_failure_does_not_stop_the_job(tmp_path) -> None:
    class BrokenStore:
        def start_task(self, *a, **k):
            raise RuntimeError("database is locked")

        def update_task(self, *a, **k):
            raise AssertionError("no task to update")

    def runner(topic, **kw):
        kw["progress"](50, "Writing")
        return _result(tmp_path)

    res = PresentationCreateTool(runner=runner, store=BrokenStore()).execute(topic="x")
    assert res.success


def test_output_dir_is_the_pipeline_folder() -> None:
    from openjarvis.presentations import pipeline
    from openjarvis.tools import presentation_tool

    assert presentation_tool._OUTPUT_DIR is pipeline.DEFAULT_FOLDER


@pytest.mark.parametrize("fails", [False, True])
def test_default_runner_closes_commons(monkeypatch, fails) -> None:
    from openjarvis.presentations import pictures
    from openjarvis.tools import presentation_tool

    made = []

    class FakeCommons:
        def __init__(self):
            self.closed = False
            made.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()

        def close(self):
            self.closed = True

    def run(topic, **kw):
        assert kw["commons"] is made[0] and not made[0].closed
        if fails:
            raise PresentationError("nope")
        return Result(Path("/tmp/x.odp"), "X", 3, 0)

    config = type(
        "C",
        (),
        {"intelligence": type("I", (), {"default_model": "m", "max_tokens": 4096})()},
    )()
    monkeypatch.setattr(pictures, "Commons", FakeCommons)
    monkeypatch.setattr(presentation_tool, "load_config", lambda: config)
    monkeypatch.setattr(
        presentation_tool, "get_engine", lambda *a, **k: ("x", object())
    )
    monkeypatch.setattr(presentation_tool, "make_presentation", run)
    if fails:
        with pytest.raises(PresentationError):
            presentation_tool._default_runner("t")
    else:
        presentation_tool._default_runner("t")
    assert made and made[0].closed
