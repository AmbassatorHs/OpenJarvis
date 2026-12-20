"""Build the .odp file by running impress_script.py with LibreOffice's Python.

The project venv cannot import LibreOffice's ``uno`` module, so the actual
Impress work happens in a separate script run by the system Python.
"""

from __future__ import annotations

import functools
import json
import os
import shutil
import signal
import subprocess
from pathlib import Path

from openjarvis.presentations.deck import PresentationError

SCRIPT_PATH = Path(__file__).with_name("impress_script.py")
UNO_PYTHON_ENV = "OPENJARVIS_UNO_PYTHON"
DEFAULT_UNO_PYTHON = "/usr/bin/python3"
_DROPPED_ENV = ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "PYTHONSTARTUP")
_STOP_GRACE_SECONDS = 15


@functools.cache
def find_uno_python() -> str | None:
    """Return a Python interpreter that can ``import uno``, or None."""
    candidate = os.environ.get(UNO_PYTHON_ENV) or DEFAULT_UNO_PYTHON
    if not Path(candidate).exists():
        return None
    try:
        probe = subprocess.run(
            [candidate, "-I", "-c", "import uno"],
            capture_output=True,
            timeout=30,
            env=_script_env(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return candidate if probe.returncode == 0 else None


def _soffice_path() -> str | None:
    return shutil.which("soffice")


def _script_env() -> dict[str, str]:
    """Return the environment without the venv leaking into the system Python."""
    env = {k: v for k, v in os.environ.items() if k not in _DROPPED_ENV}
    venv = os.environ.get("VIRTUAL_ENV")
    if venv:
        venv_bin = str(Path(venv) / "bin")
        parts = env.get("PATH", "").split(os.pathsep)
        env["PATH"] = os.pathsep.join(p for p in parts if p and p != venv_bin)
    return env


def _fail(detail: str) -> PresentationError:
    return PresentationError(f"LibreOffice couldn't build the file: {detail}")


def _stop(proc: subprocess.Popen) -> None:
    """Stop the script and its soffice: SIGTERM lets the script clean up."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=_STOP_GRACE_SECONDS)
            return
        except subprocess.TimeoutExpired:
            continue


def build_odp(
    spec: dict, out_path: Path, work_dir: Path, *, timeout: float = 180
) -> Path:
    """Write the deck to ``out_path`` as .odp; raise PresentationError on failure."""
    python = find_uno_python()
    if python is None:
        raise _fail("no Python with LibreOffice's uno module was found")
    if _soffice_path() is None:
        raise _fail("the soffice program was not found")

    out_path = Path(out_path)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    spec_path = work_dir / "deck.json"
    spec_path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    tmp_out = out_path.with_name(f".{out_path.stem}.{os.getpid()}.part.odp")

    try:
        proc = subprocess.Popen(
            [python, "-I", str(SCRIPT_PATH), str(spec_path), str(tmp_out)],
            cwd=work_dir,
            env=_script_env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
    except OSError as exc:
        raise _fail(str(exc)) from exc

    try:
        try:
            _, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            _stop(proc)
            raise _fail(f"it took longer than {timeout:g} seconds") from None
        if proc.returncode != 0 or not tmp_out.is_file():
            lines = [line for line in (stderr or "").splitlines() if line.strip()]
            detail = lines[-1].strip() if lines else f"exit code {proc.returncode}"
            raise _fail(detail)
        os.replace(tmp_out, out_path)
    finally:
        tmp_out.unlink(missing_ok=True)
    return out_path
