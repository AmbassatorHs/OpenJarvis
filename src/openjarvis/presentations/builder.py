"""Build the .odp file by running impress_script.py with LibreOffice's Python.

The project venv cannot import LibreOffice's ``uno`` module, so the actual
Impress work happens in a separate script run by the system Python.
"""

from __future__ import annotations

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
RECORD_NAME = "soffice.json"  # the script records its soffice here, next to the spec
_PROFILE_PREFIX = "ojpres-profile-"
# Longer than the script's own clean shutdown (10 s terminate + 5 s kill wait).
_STOP_GRACE_SECONDS = 20


_found_uno_python: str | None = None  # cached once found; a miss is retried


def find_uno_python() -> str | None:
    """Return a Python interpreter that can ``import uno``, or None."""
    global _found_uno_python
    if _found_uno_python is None:
        _found_uno_python = _probe_uno_python()
    return _found_uno_python


def _probe_uno_python() -> str | None:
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
    """Stop the script: SIGTERM lets it shut its soffice down, then SIGKILL."""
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


def _pids_using_profile(profile: str) -> list[int]:
    """Pids whose command line names this exact soffice profile."""
    marker = f"-env:UserInstallation=file://{profile}".encode()
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            args = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if marker in args:
            found.append(int(entry.name))
    return found


def _clean_recorded_soffice(record_path: Path) -> None:
    """Kill a soffice the script left behind and delete its profile.

    Only processes started with the recorded throwaway profile are touched, so
    a LibreOffice the user has open is never killed.
    """
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        profile = str(record["profile"])
    except (OSError, ValueError, KeyError, TypeError):
        record_path.unlink(missing_ok=True)
        return
    if Path(profile).name.startswith(_PROFILE_PREFIX):
        for pid in _pids_using_profile(profile):
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        shutil.rmtree(profile, ignore_errors=True)
    record_path.unlink(missing_ok=True)


def _publish(tmp_out: Path, out_path: Path) -> None:
    """Move the built file into place, never replacing a file already there."""
    try:
        os.link(tmp_out, out_path)  # fails if out_path exists, atomically
    except FileExistsError:
        raise _fail(f"{out_path.name} already exists") from None
    except OSError:
        # No hard links on this file system: check, then rename.
        if out_path.exists():
            raise _fail(f"{out_path.name} already exists") from None
        os.replace(tmp_out, out_path)
        return
    tmp_out.unlink(missing_ok=True)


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
    record_path = work_dir / RECORD_NAME
    _clean_recorded_soffice(record_path)  # a run killed earlier may have left one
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
        except BaseException:
            _stop(proc)
            raise
        if proc.returncode != 0 or not tmp_out.is_file():
            lines = [line for line in (stderr or "").splitlines() if line.strip()]
            detail = lines[-1].strip() if lines else f"exit code {proc.returncode}"
            raise _fail(detail)
        _publish(tmp_out, out_path)
    finally:
        _clean_recorded_soffice(record_path)
        tmp_out.unlink(missing_ok=True)
    return out_path
