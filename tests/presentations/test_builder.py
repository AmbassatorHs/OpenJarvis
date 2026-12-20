"""Tests for the LibreOffice Impress builder."""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
import sys
import time
import zipfile
import zlib
from pathlib import Path
from xml.etree import ElementTree

import pytest

from openjarvis.presentations import builder
from openjarvis.presentations.deck import PresentationError

DRAW = "{urn:oasis:names:tc:opendocument:xmlns:drawing:1.0}"


def _png(path: Path, w: int = 64, h: int = 64) -> Path:
    raw = b"".join(b"\x00" + bytes([200, 80, 40]) * w for _ in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = struct.pack(">I", len(data)) + kind + data
        return body + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    return path


def _spec(picture_path: Path | None = None) -> dict:
    picture = (
        {"path": str(picture_path), "credit": "Ann Example · CC BY 4.0 · Commons"}
        if picture_path
        else None
    )
    return {
        "title": "Global Warming",
        "subtitle": "Why it happens",
        "slides": [
            {
                "heading": "The greenhouse effect",
                "bullets": ["Gases trap heat", "CO2 keeps rising"],
                "notes": "Explain how heat is trapped near the surface.",
                "picture": picture,
            },
            {
                "heading": "Melting ice sheets",
                "bullets": ["Greenland loses ice every year"],
                "notes": "Mention sea level rise.",
                "picture": None,
            },
        ],
        "closing": {
            "heading": "What we can do",
            "bullets": ["Cut emissions"],
            "notes": "Close on hope.",
            "picture": None,
        },
        "sources": ["Climate basics — nasa.gov"],
        "sources_heading": "Sources",
    }


def test_missing_uno_python_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(builder, "find_uno_python", lambda: None)
    out = tmp_path / "out" / "deck.odp"
    out.parent.mkdir()
    with pytest.raises(PresentationError, match="LibreOffice couldn't build"):
        builder.build_odp(_spec(), out, tmp_path)
    assert not out.exists()


def test_failed_build_leaves_no_file(monkeypatch, tmp_path):
    fake = tmp_path / "fake_script.py"
    fake.write_text(
        "import sys\n"
        "open(sys.argv[2], 'w').write('half a file')\n"
        "sys.stderr.write('soffice crashed\\n')\n"
        "sys.exit(2)\n"
    )
    monkeypatch.setattr(builder, "SCRIPT_PATH", fake)
    monkeypatch.setattr(builder, "find_uno_python", lambda: sys.executable)
    monkeypatch.setattr(builder, "_soffice_path", lambda: "/usr/bin/soffice")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    out = out_dir / "deck.odp"
    with pytest.raises(PresentationError, match="soffice crashed"):
        builder.build_odp(_spec(), out, tmp_path)
    assert not out.exists()
    assert list(out_dir.iterdir()) == []
    assert (tmp_path / "deck.json").exists()


def test_never_overwrites_a_file_that_appears_during_the_build(monkeypatch, tmp_path):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    out = out_dir / "deck.odp"
    fake = tmp_path / "racing_script.py"
    fake.write_text(
        "import os, sys\n"
        "open(sys.argv[2], 'w').write('new deck')\n"
        f"open({str(out)!r}, 'w').write('the user file')\n"
    )
    monkeypatch.setattr(builder, "SCRIPT_PATH", fake)
    monkeypatch.setattr(builder, "find_uno_python", lambda: sys.executable)
    monkeypatch.setattr(builder, "_soffice_path", lambda: "/usr/bin/soffice")
    with pytest.raises(PresentationError, match="already exists"):
        builder.build_odp(_spec(), out, tmp_path)
    assert out.read_text() == "the user file"
    assert list(out_dir.iterdir()) == [out]


def test_successful_fake_build_moves_the_file(monkeypatch, tmp_path):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    out = out_dir / "deck.odp"
    fake = tmp_path / "ok_script.py"
    fake.write_text("import sys\nopen(sys.argv[2], 'w').write('new deck')\n")
    monkeypatch.setattr(builder, "SCRIPT_PATH", fake)
    monkeypatch.setattr(builder, "find_uno_python", lambda: sys.executable)
    monkeypatch.setattr(builder, "_soffice_path", lambda: "/usr/bin/soffice")
    assert builder.build_odp(_spec(), out, tmp_path) == out
    assert out.read_text() == "new deck"
    assert list(out_dir.iterdir()) == [out]


def test_find_uno_python_caches_only_success(monkeypatch, tmp_path):
    fake = tmp_path / "python3"
    monkeypatch.setenv(builder.UNO_PYTHON_ENV, str(fake))
    monkeypatch.setattr(builder, "_found_uno_python", None)
    assert builder.find_uno_python() is None
    fake.write_text("#!/bin/sh\nexit 0\n")
    fake.chmod(0o755)
    assert builder.find_uno_python() == str(fake)
    fake.unlink()
    assert builder.find_uno_python() == str(fake)


HUNG_SCRIPT = """
import json, os, signal, subprocess, sys, tempfile, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)  # hung in a pyuno call
work = os.path.dirname(os.path.abspath(sys.argv[1]))
profile = tempfile.mkdtemp(prefix="ojpres-profile-", dir=work)
sleeper = subprocess.Popen(
    [sys.executable, "-c", "import time; time.sleep(300)",
     "-env:UserInstallation=file://" + profile],
    start_new_session=True,
)
with open(os.path.join(work, "soffice.json"), "w") as fh:
    json.dump({"profile": profile, "pgid": sleeper.pid}, fh)
with open(os.path.join(work, "sleeper.txt"), "w") as fh:
    json.dump({"pid": sleeper.pid, "profile": profile}, fh)
time.sleep(300)
"""


def _gone(pid: int, wait: float = 5.0) -> bool:
    """True once ``pid`` no longer exists (or is only a zombie)."""
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except (FileNotFoundError, ProcessLookupError):
            return True
        if state == "Z":
            return True
        time.sleep(0.05)
    return False


def _run_hung(monkeypatch, tmp_path: Path, **kwargs) -> dict:
    fake = tmp_path / "hung_script.py"
    fake.write_text(HUNG_SCRIPT)
    monkeypatch.setattr(builder, "SCRIPT_PATH", fake)
    monkeypatch.setattr(builder, "find_uno_python", lambda: sys.executable)
    monkeypatch.setattr(builder, "_soffice_path", lambda: "/usr/bin/soffice")
    monkeypatch.setattr(builder, "_STOP_GRACE_SECONDS", 0.5)
    work = tmp_path / "work"
    out = tmp_path / "deck.odp"
    with pytest.raises(**kwargs):
        builder.build_odp(_spec(), out, work, timeout=3)
    record = json.loads((work / "sleeper.txt").read_text())
    assert not out.exists()
    return record


def test_timeout_kills_hung_soffice_and_removes_profile(monkeypatch, tmp_path):
    record = _run_hung(
        monkeypatch, tmp_path, expected_exception=PresentationError, match="longer"
    )
    assert _gone(record["pid"])
    assert not Path(record["profile"]).exists()
    assert not (tmp_path / "work" / "soffice.json").exists()


def test_interrupt_also_stops_script_and_soffice(monkeypatch, tmp_path):
    real_communicate = subprocess.Popen.communicate

    def interrupted(self, *args, **kwargs):
        try:
            real_communicate(self, timeout=2)
        except subprocess.TimeoutExpired:
            pass
        raise KeyboardInterrupt

    monkeypatch.setattr(subprocess.Popen, "communicate", interrupted)
    record = _run_hung(monkeypatch, tmp_path, expected_exception=KeyboardInterrupt)
    assert _gone(record["pid"])
    assert not Path(record["profile"]).exists()


def test_script_env_drops_venv_variables(monkeypatch):
    monkeypatch.setenv("VIRTUAL_ENV", "/venv")
    monkeypatch.setenv("PYTHONPATH", "/venv/lib")
    monkeypatch.setenv("PATH", "/venv/bin:/usr/bin")
    env = builder._script_env()
    assert "VIRTUAL_ENV" not in env
    assert "PYTHONPATH" not in env
    assert env["PATH"] == "/usr/bin"


@pytest.mark.skipif(
    not (builder.find_uno_python() and shutil.which("soffice")),
    reason="needs LibreOffice and a Python that can import uno",
)
def test_builds_real_odp(tmp_path):
    picture = _png(tmp_path / "pic.png")
    work = tmp_path / "work"
    work.mkdir()
    out = tmp_path / "Global Warming.odp"

    result = builder.build_odp(_spec(picture), out, work)

    assert result == out
    assert not (work / builder.RECORD_NAME).exists()
    with zipfile.ZipFile(out) as odp:
        names = odp.namelist()
        content = odp.read("content.xml").decode("utf-8")
    assert any(n.startswith("Pictures/") for n in names)
    for text in (
        "The greenhouse effect",
        "Melting ice sheets",
        "Explain how heat is trapped near the surface.",
        "Ann Example · CC BY 4.0 · Commons",
        "Climate basics — nasa.gov",
    ):
        assert text in content
    root = ElementTree.fromstring(content)
    assert len(list(root.iter(f"{DRAW}page"))) == 5
