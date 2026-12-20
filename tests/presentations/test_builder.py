"""Tests for the LibreOffice Impress builder."""

from __future__ import annotations

import shutil
import struct
import sys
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
