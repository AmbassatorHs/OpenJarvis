"""The snapshot service of one test must not run on into the next (conftest)."""

from __future__ import annotations

import threading

import pytest

from openjarvis.core.config import JarvisConfig
from openjarvis.snapshot import service


@pytest.mark.parametrize("round_", [1, 2])
def test_every_test_starts_without_a_service(round_):
    assert service.get_snapshot_service() is None
    assert "openjarvis-snapshot" not in [t.name for t in threading.enumerate()]
    assert service.start_snapshot_service(JarvisConfig()) is not None
