"""Pictures for slides from Wikimedia Commons, with licence checks and credits."""

from __future__ import annotations

import html
import logging
import re
import time
from pathlib import Path
from typing import Any, Callable

import httpx

from openjarvis.presentations.deck import Picture, PresentationError, Slide

__all__ = ["USER_AGENT", "Commons", "choose_picture"]

logger = logging.getLogger(__name__)

USER_AGENT = "OpenJarvis-presentations/0.1 (https://github.com/open-jarvis/OpenJarvis)"
ACTION_API = "https://commons.wikimedia.org/w/api.php"
REST_API = "https://api.wikimedia.org/core/v1/commons/search/page"
# the only places pictures come from (trailing "/" keeps look-alike hosts out)
PICTURE_PREFIXES = ("https://upload.wikimedia.org/", "https://thumb.wikimedia.org/")
RETRY_SLEEPS = (2, 4, 8)
BUSY_CODES = {"cirrussearch-too-busy-error"}
MIMES = {"image/jpeg", "image/png", "image/svg+xml"}
MAX_BYTES = 15 * 1024 * 1024
MAX_REDIRECTS = 3
TIMEOUT = 30.0
_TAGS = re.compile(r"<[^>]*>")
_ALLOWED = re.compile(
    r"^(public domain|cc0.*|cc by(?!-n[cd]).*|cc by-sa(?!-n[cd]).*)$", re.I
)
_NONFREE = re.compile(r"-N[CD]\b", re.I)
# A language-variant file such as "Greenhouse-Effect-mr.png" or "Map (de).svg".
_LANG_SUFFIX = re.compile(
    r"[-_ (](?P<code>[a-z]{2}(?:-[a-z]{2,4})?)\)?\.(?:svg|png|jpe?g)$", re.I
)
_EXTENSION = re.compile(r"\.(?:svg|png|jpe?g|gif|tiff?|webp)$", re.I)


_FAILURES = (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError)
MAX_QUERIES = 4
PICTURE_THINKING = 200


class _Busy(Exception):
    """The search service asked us to come back later."""


def _clean(text: str, limit: int | None = None) -> str:
    """Strip HTML tags and entities and collapse whitespace."""
    text = " ".join(html.unescape(_TAGS.sub("", text or "")).split())
    return text[:limit].rstrip() if limit else text


def _licence_ok(licence: str) -> bool:
    """Public domain, CC0, CC BY and CC BY-SA only (no NC/ND variants)."""
    return bool(_ALLOWED.match(licence.strip())) and not _NONFREE.search(licence)


def _language_ok(title: str, language: str) -> bool:
    """False for a language-variant file not in English or the deck's language."""
    match = _LANG_SUFFIX.search(title)
    if match is None:
        return True
    code = match["code"].lower().split("-")[0]
    return code in {"en", language.lower().split("-")[0]}


class Commons:
    """Searches Wikimedia Commons for freely licensed pictures."""

    def __init__(
        self,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=TIMEOUT, follow_redirects=True)
        self._sleep = sleep
        # True after a candidates() call whose every Commons request failed with
        # a network error or "too busy" (lets the caller stop trying).
        self.unreachable = False

    def close(self) -> None:
        """Close the HTTP client if this object created it."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> Commons:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _get(self, url: str, params: dict[str, Any]) -> httpx.Response:
        return self._client.get(
            url, params=params, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT
        )

    def _action_search(self, query: str, limit: int) -> list[str]:
        params = {
            "action": "query",
            "format": "json",
            "list": "search",
            "srsearch": query,
            "srnamespace": 6,
            "srlimit": limit,
        }
        for attempt in range(len(RETRY_SLEEPS) + 1):
            resp = self._get(ACTION_API, params)
            if resp.status_code != 429 and resp.status_code < 500:
                resp.raise_for_status()
                data = resp.json()
                error = data.get("error")
                code = error.get("code") if isinstance(error, dict) else error
                if code is None:
                    return [h["title"] for h in data["query"]["search"]]
                if code not in BUSY_CODES:
                    raise ValueError(f"search error: {code}")
            if attempt < len(RETRY_SLEEPS):
                self._sleep(RETRY_SLEEPS[attempt])
        raise _Busy

    def _rest_search(self, query: str, limit: int) -> list[str]:
        resp = self._get(REST_API, {"q": query, "limit": limit})
        resp.raise_for_status()
        keys = [p.get("key", "") for p in resp.json().get("pages", [])]
        return [k for k in keys if k.startswith("File:")]

    def _search(self, query: str, limit: int) -> list[str] | None:
        """Search titles (spaces, not underscores); [] on a failure.

        None means both searches failed with network or "too busy" errors.
        """
        offline = 0
        try:
            titles = self._action_search(query, limit)
            if titles:
                return [t.replace("_", " ") for t in titles]
        except _FAILURES + (_Busy,) as exc:
            offline += isinstance(exc, (httpx.HTTPError, _Busy))
            logger.warning("Commons action search failed: %s", exc)
        try:
            return [t.replace("_", " ") for t in self._rest_search(query, limit)]
        except _FAILURES as exc:
            offline += isinstance(exc, httpx.HTTPError)
            logger.warning("Commons REST search failed: %s", exc)
            return None if offline == 2 else []

    def _lookup(self, titles: list[str]) -> list[dict] | None:
        """Image info for the titles, keeping only usable pictures in order.

        None means the request failed with a network error.
        """
        params = {
            "action": "query",
            "format": "json",
            "prop": "imageinfo",
            "titles": "|".join(titles),
            "iiprop": "url|extmetadata|mime",
            "iiurlwidth": 1280,
            "iiextmetadatafilter": "LicenseShortName|Artist|ImageDescription",
        }
        try:
            resp = self._get(ACTION_API, params)
            resp.raise_for_status()
            pages = list(resp.json()["query"]["pages"].values())
        except _FAILURES as exc:
            logger.warning("Commons image info failed: %s", exc)
            return None if isinstance(exc, httpx.HTTPError) else []
        by_title = {}
        for page in pages:
            try:
                info = page["imageinfo"][0]
                meta = info.get("extmetadata", {})
                licence = _clean(meta.get("LicenseShortName", {}).get("value", ""))
                thumb = info.get("thumburl")
                if (
                    info.get("mime") not in MIMES
                    or not isinstance(thumb, str)
                    or not thumb.startswith(PICTURE_PREFIXES)
                    or not _licence_ok(licence)
                ):
                    continue
                title = page["title"].replace("_", " ")
                by_title[title] = {
                    "title": title,
                    "description": _clean(
                        meta.get("ImageDescription", {}).get("value", "")
                    ),
                    "thumburl": thumb,
                    "licence": licence,
                    "artist": _clean(meta.get("Artist", {}).get("value", "")),
                }
            except (KeyError, IndexError, AttributeError, TypeError):
                continue
        return [by_title[t] for t in titles if t in by_title]

    def candidates(
        self, terms: list[str], limit: int = 6, language: str = "en"
    ) -> list[dict]:
        """Freely licensed picture candidates for the search terms (never raises).

        Tries all terms together, then each term alone, until one query yields
        usable pictures (at most MAX_QUERIES queries). Language-variant files
        (e.g. "...-mr.png") are skipped unless in English or ``language``.
        """
        terms = [t.strip() for t in terms if t and t.strip()]
        queries = [" ".join(terms)] if terms else []
        if len(terms) > 1:
            queries += terms
        queries = list(dict.fromkeys(queries))[:MAX_QUERIES]
        reached = False
        self.unreachable = False
        for query in queries:
            titles = self._search(query, limit * 3)
            reached = reached or titles is not None
            if not titles:
                continue
            info = self._lookup(list(dict.fromkeys(titles)))
            found = [c for c in info or [] if _language_ok(c["title"], language)]
            if found:
                return found[:limit]
        self.unreachable = bool(queries) and not reached
        return []

    def _fetch_to(self, url: str, path: Path) -> None:
        """Stream ``url`` into ``path``, following redirects on the upload host."""
        for _ in range(MAX_REDIRECTS + 1):
            with self._client.stream(
                "GET",
                url,
                headers={"User-Agent": USER_AGENT},
                timeout=TIMEOUT,
                follow_redirects=False,
            ) as resp:
                if resp.is_redirect:
                    url = str(resp.url.join(resp.headers.get("location", "")))
                    if not url.startswith(PICTURE_PREFIXES):
                        raise _off_upload()
                    continue
                resp.raise_for_status()
                size = 0
                with path.open("wb") as fh:
                    for chunk in resp.iter_bytes():
                        size += len(chunk)
                        if size > MAX_BYTES:
                            raise PresentationError("picture too large")
                        fh.write(chunk)
                return
        raise PresentationError("too many redirects for the picture")

    def download(self, candidate: dict, dest_dir: Path) -> Path:
        """Download the candidate's 1280 px thumbnail into dest_dir.

        Only upload.wikimedia.org and thumb.wikimedia.org are fetched from, also
        after redirects.
        """
        url = candidate["thumburl"]
        if not url.startswith(PICTURE_PREFIXES):
            raise _off_upload()
        ext = Path(url.split("?")[0]).suffix.lower()
        if not re.fullmatch(r"\.[a-z0-9]{2,5}", ext):
            ext = ".jpg"
        stem = re.sub(r"[^A-Za-z0-9]+", "-", candidate["title"].removeprefix("File:"))
        stem = (
            stem.rsplit("-", 1)[0]
            if stem.lower().endswith(("-jpg", "-png", "-svg", "-jpeg"))
            else stem
        )
        stem = stem.strip("-")[:60] or "picture"
        dest_dir.mkdir(parents=True, exist_ok=True)
        path = dest_dir / f"{stem}{ext}"
        n = 2
        while path.exists():
            path = dest_dir / f"{stem}-{n}{ext}"
            n += 1
        try:
            self._fetch_to(url, path)
        except (httpx.HTTPError, PresentationError, OSError):
            path.unlink(missing_ok=True)
            raise
        return path


def _same_name(artist: str, title: str) -> bool:
    """True when the 'artist' is just the file name (no real author known)."""
    name = _EXTENSION.sub("", title.removeprefix("File:"))
    return artist.replace("_", " ").casefold() == name.replace("_", " ").casefold()


def _off_upload() -> PresentationError:
    return PresentationError("picture not on upload.wikimedia.org")


def _credit(candidate: dict) -> str:
    artist = _clean(candidate.get("artist", ""))
    if not artist or _same_name(artist, candidate["title"]):
        artist = "Unknown author"
    return f"{_clean(artist, 60)} · {candidate['licence']} · Wikimedia Commons"


def choose_picture(
    llm: Any, commons: Commons, slide: Slide, dest_dir: Path, language: str = "en"
) -> Picture | None:
    """Let the model pick the best fitting picture, or none; never raises.

    ``language`` is the deck's language code, so labelled diagrams in other
    languages are skipped or avoided.
    """
    found = commons.candidates(slide.image_terms, language=language)
    if not found:
        return None
    listing = "\n".join(
        f"{i}. {c['title']} — {_clean(c['description'], 200)}"
        for i, c in enumerate(found)
    )
    system = (
        "You choose a picture for one presentation slide. Pick the candidate that "
        "clearly illustrates the slide's content. Prefer photos. Avoid "
        "diagrams, maps or charts whose labels are not in "
        f"{language} (the deck's language). If none truly fits, answer none. "
        'Reply with JSON only: {"pick": <index>} or {"pick": "none"}.'
    )
    user = (
        f"Slide heading: {slide.heading}\n"
        "Slide bullets:\n" + "\n".join(f"- {b}" for b in slide.bullets) + "\n\n"
        f"Candidates:\n{listing}"
    )
    try:
        reply = llm.ask_json("picture", system, user, thinking_budget=PICTURE_THINKING)
    except PresentationError as exc:
        logger.warning("Picture pick failed: %s", exc)
        return None
    pick = reply.get("pick") if isinstance(reply, dict) else None
    if isinstance(pick, str) and pick.strip().isdigit():
        pick = int(pick.strip())
    if (
        isinstance(pick, bool)
        or not isinstance(pick, int)
        or not 0 <= pick < len(found)
    ):
        return None
    chosen = found[pick]
    try:
        path = commons.download(chosen, dest_dir)
    except (httpx.HTTPError, PresentationError, OSError) as exc:
        logger.warning("Picture download failed: %s", exc)
        return None
    return Picture(str(path), _credit(chosen))
