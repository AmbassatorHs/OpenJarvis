"""Background prompt-cache warm-up."""

from __future__ import annotations

from openjarvis.agents.warmup import keep_snapshot_warm, warm_up_in_background


class _Agent:
    def __init__(self, results):
        self.results = list(results)
        self.calls = 0

    def warm_up(self):
        self.calls += 1
        return self.results.pop(0)


def test_retries_until_engine_answers():
    agent = _Agent([False, False, True])
    thread = warm_up_in_background(agent, sleep=lambda s: None)
    thread.join(timeout=5)
    assert agent.calls == 3


def test_gives_up_after_attempts():
    agent = _Agent([False] * 3)
    thread = warm_up_in_background(agent, attempts=3, sleep=lambda s: None)
    thread.join(timeout=5)
    assert agent.calls == 3


def test_agents_without_warm_up_are_skipped():
    assert warm_up_in_background(object()) is None


class _SnapshotAgent:
    """Records the pinned snapshot each warm-up would put in the prompt."""

    def __init__(self):
        self.seen = []

    def warm_up(self):
        from openjarvis.snapshot.pin import pinned_snapshot

        self.seen.append(pinned_snapshot())
        return True


class _Service:
    def __init__(self, text):
        self.text = text
        self.listeners = []

    def on_refreshed(self, listener):
        self.listeners.append(listener)

    def render(self):
        return self.text

    def refreshed(self):
        for listener in self.listeners:
            thread = listener()
            if thread is not None:
                thread.join(timeout=5)


def test_snapshot_text_is_warmed_once_per_change():
    agent, service = _SnapshotAgent(), _Service("inbox: 1 unread")
    keep_snapshot_warm(agent, service)
    service.refreshed()
    service.refreshed()  # same text: the cache already holds it
    service.text = "inbox: 2 unread"
    service.refreshed()
    assert agent.seen == ["inbox: 1 unread", "inbox: 2 unread"]


def test_failed_snapshot_warm_up_is_tried_again():
    agent, service = _Agent([False, True]), _Service("inbox: 1 unread")
    keep_snapshot_warm(agent, service, sleep=lambda s: None)
    service.refreshed()
    service.refreshed()
    assert agent.calls == 2


def test_snapshot_warm_up_needs_an_agent_and_a_service():
    service = _Service("x")
    keep_snapshot_warm(object(), service)
    keep_snapshot_warm(_SnapshotAgent(), None)
    assert service.listeners == []
