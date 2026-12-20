"""Build an Impress .odp from a deck spec, using LibreOffice's UNO API.

Run by the *system* Python (the one that can ``import uno``), never imported
by OpenJarvis:

    python3 impress_script.py SPEC.json OUT.odp

Starts its own hidden soffice with a throwaway profile, so a LibreOffice the
user has open is never touched. Exit 0 on success; exit 2 with a one-line
message on stderr on any failure.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any

TEMPLATE = "/usr/lib64/libreoffice/share/template/common/presnt/Blue_Curve.otp"
TITLE_MASTER = "Blue_Curve"
CONTENT_MASTER = "Blue_Curve1"
LAYOUT_TITLE = 0
LAYOUT_CONTENT = 1
CONNECT_SECONDS = 60
TEXT_SHARE = 0.55  # outliner width share when the slide has a picture
GAP = 500  # 5 mm, in 1/100 mm
CREDIT_HEIGHT = 900  # room for two lines of 10 pt text
CREDIT_POINTS = 10.0
RECORD_NAME = "soffice.json"  # read by builder.py to clean up after a hang
TERMINATE_WAIT = 10  # seconds; builder.py waits longer than this + KILL_WAIT
KILL_WAIT = 5


class Stopped(BaseException):
    """Raised on SIGTERM; a BaseException so no ``except Exception`` eats it."""


def _on_sigterm(signum: int, frame: Any) -> None:
    raise Stopped("stopped before the file was finished")


def _prop(name: str, value: Any) -> Any:
    from com.sun.star.beans import PropertyValue

    p = PropertyValue()
    p.Name, p.Value = name, value
    return p


class Office:
    """A private headless soffice, always shut down and cleaned up on exit."""

    def __init__(self, record_path: str | None = None) -> None:
        self.record_path = record_path
        self.profile: str | None = None
        self.proc: subprocess.Popen | None = None
        self.desktop: Any = None
        self.ctx: Any = None

    def __enter__(self) -> Office:
        try:
            self._start()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        self.close()
        return False

    def _start(self) -> None:
        import uno

        soffice = shutil.which("soffice")
        if soffice is None:
            raise RuntimeError("the soffice program was not found")
        self.profile = tempfile.mkdtemp(prefix="ojpres-profile-")
        self._record()  # before soffice starts, so a hang is always covered
        pipe = f"ojpres_{os.getpid()}"
        self.proc = subprocess.Popen(
            [
                soffice,
                "--headless",
                "--invisible",
                "--norestore",
                "--nologo",
                f"-env:UserInstallation=file://{self.profile}",
                f"--accept=pipe,name={pipe};urp;",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self._record()
        local = uno.getComponentContext()
        resolver = local.ServiceManager.createInstanceWithContext(
            "com.sun.star.bridge.UnoUrlResolver", local
        )
        deadline = time.monotonic() + CONNECT_SECONDS
        while self.ctx is None:
            try:
                self.ctx = resolver.resolve(
                    f"uno:pipe,name={pipe};urp;StarOffice.ComponentContext"
                )
            except Exception:
                if self.proc.poll() is not None:
                    raise RuntimeError("soffice stopped while starting") from None
                if time.monotonic() > deadline:
                    raise RuntimeError("soffice did not start in time") from None
                time.sleep(0.2)
        self.desktop = self.ctx.ServiceManager.createInstanceWithContext(
            "com.sun.star.frame.Desktop", self.ctx
        )

    def _record(self) -> None:
        """Write the profile and soffice group to the record file, atomically."""
        if not self.record_path:
            return
        data = {"profile": self.profile, "pgid": self.proc.pid if self.proc else None}
        tmp = f"{self.record_path}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh)
        os.replace(tmp, self.record_path)

    def close(self) -> None:
        """Shut soffice down (killing it if needed) and delete the profile."""
        signal.signal(signal.SIGTERM, signal.SIG_IGN)  # finish cleaning up first
        try:
            if self.proc is not None:
                if self.desktop is not None:
                    try:
                        self.desktop.terminate()
                        self.proc.wait(timeout=TERMINATE_WAIT)
                    except BaseException:
                        pass
                _kill_group(self.proc)  # whatever is still running
        finally:
            if self.profile:
                shutil.rmtree(self.profile, ignore_errors=True)
            if self.record_path:
                try:
                    os.remove(self.record_path)
                except OSError:
                    pass


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(timeout=KILL_WAIT)
    except Exception:
        pass


def _shapes(page: Any) -> list[Any]:
    return [page.getByIndex(i) for i in range(page.Count)]


def _shape(page: Any, kind: str) -> Any:
    for shape in _shapes(page):
        if shape.ShapeType.endswith(kind):
            return shape
    return None


def _master(doc: Any, name: str, fallback_index: int) -> Any:
    masters = doc.MasterPages
    for i in range(masters.Count):
        if masters.getByIndex(i).Name == name:
            return masters.getByIndex(i)
    return masters.getByIndex(min(fallback_index, masters.Count - 1))


def _autofit(shape: Any) -> None:
    """Shrink the text on overflow instead of letting it spill off the shape."""
    import uno

    shape.TextAutoGrowHeight = False
    shape.TextFitToSize = uno.Enum("com.sun.star.drawing.TextFitToSizeType", "AUTOFIT")


def _fill(shape: Any, text: str) -> None:
    """Put ``text`` in a placeholder without letting the placeholder grow."""
    pos, size = shape.Position, shape.Size
    _autofit(shape)
    shape.String = text
    shape.Size = size
    shape.Position = pos


def _set_notes(page: Any, text: str) -> None:
    notes = _shape(page.NotesPage, "NotesShape")
    if notes is not None and text:
        notes.String = text


def _new_page(doc: Any, master: Any, layout: int) -> Any:
    pages = doc.DrawPages
    page = pages.insertNewByIndex(pages.Count - 1)
    page.MasterPage = master
    page.Layout = layout
    return page


def _graphic_ratio(graphic: Any) -> float:
    """Width / height of the graphic, from its pixel or physical size."""
    for prop in ("SizePixel", "Size100thMM"):
        try:
            size = getattr(graphic, prop)
        except Exception:
            continue
        if size is not None and size.Width > 0 and size.Height > 0:
            return size.Width / size.Height
    return 1.0


def _add_picture(
    doc: Any, ctx: Any, page: Any, area: tuple[int, int, int, int], picture: dict
) -> None:
    """Fit the picture into ``area`` (x, y, w, h), keeping its aspect ratio,
    with its credit line directly under it; both centred in the area."""
    import uno
    from com.sun.star.awt import Point, Size

    x, y, w, h = area
    provider = ctx.ServiceManager.createInstanceWithContext(
        "com.sun.star.graphic.GraphicProvider", ctx
    )
    url = uno.systemPathToFileUrl(os.path.abspath(picture["path"]))
    graphic = provider.queryGraphic((_prop("URL", url),))
    if graphic is None:
        raise RuntimeError(f"could not read picture {picture['path']}")
    ratio = _graphic_ratio(graphic)
    max_h = h - CREDIT_HEIGHT - GAP // 2
    pic_w = min(w, int(max_h * ratio))
    pic_h = int(pic_w / ratio)
    top = y + (h - (pic_h + GAP // 2 + CREDIT_HEIGHT)) // 2
    left = x + (w - pic_w) // 2

    shape = doc.createInstance("com.sun.star.drawing.GraphicObjectShape")
    shape.Graphic = graphic
    page.add(shape)
    shape.Size = Size(pic_w, pic_h)
    shape.Position = Point(left, top)

    credit_text = picture.get("credit") or ""
    if credit_text:
        from com.sun.star.drawing.TextVerticalAdjust import TOP as V_TOP
        from com.sun.star.style.ParagraphAdjust import CENTER as P_CENTER

        credit = doc.createInstance("com.sun.star.drawing.TextShape")
        page.add(credit)
        credit.Size = Size(w, CREDIT_HEIGHT)
        credit.Position = Point(x, top + pic_h + GAP // 2)
        _autofit(credit)
        credit.TextAutoGrowWidth = False
        credit.TextWordWrap = True
        credit.TextVerticalAdjust = V_TOP
        credit.String = credit_text
        cursor = credit.getText().createTextCursor()
        cursor.gotoStart(False)
        cursor.gotoEnd(True)
        cursor.CharHeight = CREDIT_POINTS
        cursor.ParaAdjust = P_CENTER


def _content_slide(doc: Any, ctx: Any, master: Any, slide: dict) -> Any:
    from com.sun.star.awt import Size

    page = _new_page(doc, master, LAYOUT_CONTENT)
    title = _shape(page, "TitleTextShape")
    if title is not None:
        _fill(title, slide.get("heading", ""))
    outliner = _shape(page, "OutlinerShape")
    bullets = [b for b in slide.get("bullets") or [] if b.strip()]
    picture = slide.get("picture")
    if outliner is not None:
        pos, size = outliner.Position, outliner.Size
        if bullets:
            _fill(outliner, "\n".join(bullets))
        if picture:
            text_w = int(size.Width * TEXT_SHARE)
            pic_x = pos.X + text_w + GAP
            area = (pic_x, pos.Y, pos.X + size.Width - pic_x, size.Height)
            if bullets:
                outliner.Size = Size(text_w, size.Height)
            else:
                area = (pos.X, pos.Y, size.Width, size.Height)
            _add_picture(doc, ctx, page, area, picture)
        if not bullets:
            page.remove(outliner)
    _set_notes(page, slide.get("notes", ""))
    return page


def build(spec: dict, out_path: str, record_path: str | None = None) -> None:
    """Build the whole deck from ``spec`` and save it to ``out_path``."""
    import uno

    if not os.path.isfile(TEMPLATE):
        raise RuntimeError(f"template not found: {TEMPLATE}")
    with Office(record_path) as office:
        doc = office.desktop.loadComponentFromURL(
            uno.systemPathToFileUrl(TEMPLATE),
            "_blank",
            0,
            (_prop("AsTemplate", True), _prop("Hidden", True)),
        )
        if doc is None:
            raise RuntimeError("could not open the Impress template")
        try:
            pages = doc.DrawPages
            sample_pages = pages.Count
            title_master = _master(doc, TITLE_MASTER, 0)
            content_master = _master(doc, CONTENT_MASTER, 1)

            first = _new_page(doc, title_master, LAYOUT_TITLE)
            title = _shape(first, "TitleTextShape")
            if title is not None:
                _fill(title, spec.get("title", ""))
            subtitle = _shape(first, "SubtitleShape")
            if subtitle is not None:
                if spec.get("subtitle"):
                    _fill(subtitle, spec["subtitle"])
                else:
                    first.remove(subtitle)

            for slide in spec.get("slides") or []:
                _content_slide(doc, office.ctx, content_master, slide)
            if spec.get("closing"):
                _content_slide(doc, office.ctx, content_master, spec["closing"])
            sources = {
                "heading": spec.get("sources_heading") or "Sources",
                "bullets": spec.get("sources") or [],
                "notes": "",
                "picture": None,
            }
            _content_slide(doc, office.ctx, content_master, sources)

            for _ in range(sample_pages):
                pages.remove(pages.getByIndex(0))

            target = uno.systemPathToFileUrl(os.path.abspath(out_path))
            doc.storeToURL(target, (_prop("FilterName", "impress8"),))
        finally:
            try:
                doc.close(True)
            except Exception:
                pass
    if not os.path.isfile(out_path):
        raise RuntimeError("LibreOffice did not write the file")


def _one_line(exc: BaseException) -> str:
    text = getattr(exc, "Message", "") or str(exc) or type(exc).__name__
    return " ".join(str(text).split())


def main(argv: list[str]) -> int:
    """Entry point: ``impress_script.py SPEC.json OUT.odp``."""
    if len(argv) != 3:
        print("usage: impress_script.py SPEC.json OUT.odp", file=sys.stderr)
        return 2
    signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        with open(argv[1], encoding="utf-8") as fh:
            spec = json.load(fh)
        record = os.path.join(os.path.dirname(os.path.abspath(argv[1])), RECORD_NAME)
        build(spec, argv[2], record)
    except BaseException as exc:  # one line, whatever went wrong
        print(f"impress_script: {_one_line(exc)}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
