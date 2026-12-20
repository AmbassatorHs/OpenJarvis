"""Tests for the Wikimedia Commons picture search (no real network)."""

from __future__ import annotations

import httpx
import pytest

from openjarvis.presentations.deck import PresentationError, Slide
from openjarvis.presentations.pictures import USER_AGENT, Commons, choose_picture

PNG = b"\x89PNG fake image bytes"


def _info(
    title, mime="image/jpeg", licence="CC BY-SA 4.0", artist="<a href='x'>Ann</a>"
):
    return {
        "title": title,
        "imageinfo": [
            {
                "mime": mime,
                "thumburl": f"https://upload.wikimedia.org/thumb/{title[5:]}.jpg",
                "extmetadata": {
                    "LicenseShortName": {"value": licence},
                    "Artist": {"value": artist},
                    "ImageDescription": {"value": "<b>A</b> glacier"},
                },
            }
        ],
    }


def _handler(search, infos, seen=None, busy=0):
    state = {"busy": busy}

    def handle(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        url = str(request.url)
        if request.url.host == "upload.wikimedia.org":
            return httpx.Response(200, content=PNG)
        if request.url.host == "api.wikimedia.org":
            return httpx.Response(200, json={"pages": [{"key": k} for k in search]})
        params = request.url.params
        if params.get("list") == "search":
            if state["busy"] > 0:
                state["busy"] -= 1
                return httpx.Response(
                    200, json={"error": {"code": "cirrussearch-too-busy-error"}}
                )
            return httpx.Response(
                200,
                json={"query": {"search": [{"title": k} for k in search]}},
            )
        assert "imageinfo" in url
        return httpx.Response(
            200, json={"query": {"pages": {str(i): p for i, p in enumerate(infos)}}}
        )

    return handle


def _commons(handler, sleeps=None):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return Commons(
        client, sleep=(sleeps.append if sleeps is not None else lambda s: None)
    )


def test_filters_licence_and_mime():
    infos = [
        _info("File:a.jpg"),
        _info("File:b.ogg", mime="application/ogg"),
        _info("File:c.jpg", licence="All rights reserved"),
        _info("File:d.jpg", licence="Public domain"),
        _info("File:e.jpg", licence="CC BY-NC 4.0"),
    ]
    commons = _commons(_handler([i["title"] for i in infos], infos))
    got = commons.candidates(["glacier"])
    assert [c["licence"] for c in got] == ["CC BY-SA 4.0", "Public domain"]
    assert got[0]["artist"] == "Ann"
    assert got[0]["description"] == "A glacier"


def test_busy_then_rest_fallback():
    sleeps: list[float] = []
    infos = [_info("File:a.jpg")]
    commons = _commons(_handler(["File:a.jpg", "Category:Ice"], infos, busy=4), sleeps)
    got = commons.candidates(["glacier"])
    assert sleeps == [2, 4, 8]
    assert [c["title"] for c in got] == ["File:a.jpg"]


def test_offline_gives_text_only(tmp_path):
    def boom(request):
        raise httpx.ConnectError("offline")

    commons = _commons(boom)
    assert commons.candidates(["x"]) == []

    class LLM:
        def ask_json(self, *a, **k):
            raise AssertionError("must not ask the model without candidates")

    slide = Slide("Heading", ["b"], "n", ["x"])
    assert choose_picture(LLM(), commons, slide, tmp_path) is None


def test_user_agent_is_generic():
    seen: list[httpx.Request] = []
    commons = _commons(_handler(["File:a.jpg"], [_info("File:a.jpg")], seen))
    commons.candidates(["x"])
    assert seen
    for r in seen:
        assert r.headers["user-agent"] == USER_AGENT
    assert "@" not in USER_AGENT


def test_model_says_none(tmp_path):
    seen: list[httpx.Request] = []
    infos = [_info("File:a.jpg")]
    commons = _commons(_handler(["File:a.jpg"], infos, seen))

    class LLM:
        def ask_json(self, stage, system, user, **kw):
            return {"pick": "none"}

    slide = Slide("Heading", ["b"], "n", ["x"])
    assert choose_picture(LLM(), commons, slide, tmp_path) is None
    assert not any(r.url.host == "upload.wikimedia.org" for r in seen)
    assert list(tmp_path.iterdir()) == []


def test_pick_downloads_with_credit(tmp_path):
    infos = [_info("File:a.jpg"), _info("File:b.jpg", artist="Bob" * 30)]
    commons = _commons(_handler([i["title"] for i in infos], infos))

    class LLM:
        def ask_json(self, stage, system, user, **kw):
            assert "glacier" in user
            return {"pick": 1}

    slide = Slide("Heading", ["b"], "n", ["x"])
    pic = choose_picture(LLM(), commons, slide, tmp_path)
    assert pic is not None
    assert open(pic.path, "rb").read() == PNG
    assert pic.credit == f"{'Bob' * 20} · CC BY-SA 4.0 · Wikimedia Commons"


@pytest.mark.parametrize("bad", [{"pick": 9}, {"pick": "x"}, {}, [1]])
def test_invalid_pick_is_none(tmp_path, bad):
    infos = [_info("File:a.jpg")]
    commons = _commons(_handler(["File:a.jpg"], infos))

    class LLM:
        def ask_json(self, *a, **k):
            return bad

    assert choose_picture(LLM(), commons, Slide("H", [], "n", ["x"]), tmp_path) is None


def test_model_error_is_none(tmp_path):
    commons = _commons(_handler(["File:a.jpg"], [_info("File:a.jpg")]))

    class LLM:
        def ask_json(self, *a, **k):
            raise PresentationError("bad json")

    assert choose_picture(LLM(), commons, Slide("H", [], "n", ["x"]), tmp_path) is None


def test_rest_underscored_keys_match_spaced_titles():
    info = _info("File:Foo bar.jpg")
    commons = _commons(_handler(["File:Foo_bar.jpg"], [info], busy=4))
    got = commons.candidates(["x"])
    assert [c["title"] for c in got] == ["File:Foo bar.jpg"]


def test_relaxes_to_single_term_and_caps_limit():
    infos = [_info(f"File:p{i}.jpg") for i in range(9)]
    queries: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        if request.url.host == "api.wikimedia.org":
            return httpx.Response(200, json={"pages": []})
        if params.get("list") == "search":
            q = params["srsearch"]
            queries.append(q)
            hits = [{"title": i["title"]} for i in infos] if q == "glacier" else []
            return httpx.Response(200, json={"query": {"search": hits}})
        return httpx.Response(
            200, json={"query": {"pages": {str(n): p for n, p in enumerate(infos)}}}
        )

    got = _commons(handle).candidates(["glacier", "melting", "Alaska"], limit=4)
    assert queries == ["glacier melting Alaska", "glacier"]
    assert len(got) == 4


@pytest.mark.parametrize("body", [[1, 2], {"error": "x"}, "text"])
def test_malformed_action_body_never_raises(body):
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.wikimedia.org":
            return httpx.Response(200, json={"pages": []})
        return httpx.Response(200, json=body)

    assert _commons(handle).candidates(["x", "y"]) == []


def test_pick_uses_small_thinking_budget(tmp_path):
    commons = _commons(_handler(["File:a.jpg"], [_info("File:a.jpg")]))
    budgets = []

    class LLM:
        def ask_json(self, stage, system, user, *, thinking_budget=None):
            budgets.append(thinking_budget)
            return {"pick": "none"}

    choose_picture(LLM(), commons, Slide("H", [], "n", ["x"]), tmp_path)
    assert budgets == [200]


def test_language_variant_files_are_dropped():
    names = [
        "File:Greenhouse-Effect-mr.png",
        "File:Greenhouse effect.png",
        "File:Effect (de).svg",
        "File:Effect-en.svg",
        "File:Effekt_el.png",
        "File:Map pt-br.svg",
    ]
    infos = [_info(n) for n in names]
    commons = _commons(_handler(names, infos))
    got = [c["title"] for c in commons.candidates(["greenhouse"], language="el")]
    assert got == [
        "File:Greenhouse effect.png",
        "File:Effect-en.svg",
        "File:Effekt el.png",
    ]
    got = [c["title"] for c in commons.candidates(["greenhouse"])]
    assert got == ["File:Greenhouse effect.png", "File:Effect-en.svg"]


def test_pick_prompt_prefers_photos_in_the_deck_language(tmp_path):
    commons = _commons(_handler(["File:a.jpg"], [_info("File:a.jpg")]))
    prompts = []

    class LLM:
        def ask_json(self, stage, system, user, **kw):
            prompts.append(system + user)
            return {"pick": "none"}

    choose_picture(LLM(), commons, Slide("H", ["b"], "n", ["x"]), tmp_path, "el")
    assert "Prefer photos" in prompts[0]
    assert "not in el" in prompts[0]


def test_credit_unknown_author_when_artist_is_the_file_name(tmp_path):
    infos = [_info("File:Glacier melt 2019.jpg", artist="glacier_melt 2019")]
    commons = _commons(_handler([infos[0]["title"]], infos))

    class LLM:
        def ask_json(self, *a, **k):
            return {"pick": 0}

    pic = choose_picture(LLM(), commons, Slide("H", ["b"], "n", ["x"]), tmp_path)
    assert pic is not None
    assert pic.credit == "Unknown author · CC BY-SA 4.0 · Wikimedia Commons"


def test_unreachable_flag_only_for_network_or_busy_failures():
    def boom(request):
        raise httpx.ConnectError("offline")

    commons = _commons(boom)
    assert commons.candidates(["x", "y"]) == []
    assert commons.unreachable

    def malformed(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.wikimedia.org":
            return httpx.Response(200, json={"pages": []})
        return httpx.Response(200, json=[1, 2])

    commons = _commons(malformed)
    assert commons.candidates(["x"]) == []
    assert not commons.unreachable

    commons = _commons(_handler(["File:a.jpg"], [_info("File:a.jpg")]))
    assert commons.candidates(["x"])
    assert not commons.unreachable


def test_thumbnails_off_upload_wikimedia_are_skipped():
    good, bad = _info("File:a.jpg"), _info("File:b.jpg")
    bad["imageinfo"][0]["thumburl"] = "https://evil.example/b.jpg"
    http = _info("File:c.jpg")
    http["imageinfo"][0]["thumburl"] = "http://upload.wikimedia.org/c.jpg"
    infos = [good, bad, http]
    commons = _commons(_handler([i["title"] for i in infos], infos))
    assert [c["title"] for c in commons.candidates(["x"])] == ["File:a.jpg"]


def test_download_refuses_a_redirect_off_upload_wikimedia(tmp_path):
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.host == "upload.wikimedia.org":
            return httpx.Response(302, headers={"location": "https://evil.example/x"})
        return httpx.Response(200, content=PNG)

    commons = _commons(handle)
    candidate = {
        "title": "File:a.jpg",
        "thumburl": "https://upload.wikimedia.org/thumb/a.jpg",
    }
    with pytest.raises(PresentationError, match="upload.wikimedia.org"):
        commons.download(candidate, tmp_path)
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(PresentationError, match="upload.wikimedia.org"):
        commons.download({**candidate, "thumburl": "https://evil.example/a"}, tmp_path)
    assert [r.url.host for r in seen] == ["upload.wikimedia.org"]


def test_download_follows_a_redirect_on_upload_wikimedia(tmp_path):
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/thumb/a.jpg":
            return httpx.Response(302, headers={"location": "/thumb/b.jpg"})
        return httpx.Response(200, content=PNG)

    commons = _commons(handle)
    candidate = {
        "title": "File:a.jpg",
        "thumburl": "https://upload.wikimedia.org/thumb/a.jpg",
    }
    assert commons.download(candidate, tmp_path).read_bytes() == PNG


def test_close_closes_an_own_client_only():
    closed = []

    class Client(httpx.Client):
        def close(self):
            closed.append(True)
            super().close()

    given = Client()
    with Commons(given):
        pass
    assert closed == []
    commons = Commons()
    commons.close()
    assert commons._client.is_closed


THUMB = "https://thumb.wikimedia.org/wikipedia/commons/thumb/a/ab/a.jpg/1280px-a.jpg"


def test_thumb_host_thumbnail_is_accepted_and_downloaded(tmp_path):
    info = _info("File:a.jpg")
    info["imageinfo"][0]["thumburl"] = THUMB
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.host == "thumb.wikimedia.org":
            seen.append(request)
            return httpx.Response(200, content=PNG)
        return _handler(["File:a.jpg"], [info])(request)

    commons = _commons(handle)
    found = commons.candidates(["x"])
    assert [c["thumburl"] for c in found] == [THUMB]
    assert commons.download(found[0], tmp_path).read_bytes() == PNG
    assert len(seen) == 1


@pytest.mark.parametrize(
    "bad", ["https://thumb.wikimedia.org.evil/x.jpg", "https://example.org/x.jpg"]
)
def test_look_alike_and_other_hosts_are_rejected(tmp_path, bad):
    info = _info("File:a.jpg")
    info["imageinfo"][0]["thumburl"] = bad
    commons = _commons(_handler(["File:a.jpg"], [info]))
    assert commons.candidates(["x"]) == []
    with pytest.raises(PresentationError):
        commons.download({"title": "File:a.jpg", "thumburl": bad}, tmp_path)


def test_redirect_thumb_to_upload_followed_and_other_host_refused(tmp_path):
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.host == "thumb.wikimedia.org":
            target = (
                "https://upload.wikimedia.org/x.jpg"
                if request.url.path.endswith("ok.jpg")
                else "https://evil.example/x.jpg"
            )
            return httpx.Response(302, headers={"location": target})
        if request.url.host == "upload.wikimedia.org":
            return httpx.Response(200, content=PNG)
        raise AssertionError("fetched an unexpected host")

    commons = _commons(handle)
    base = "https://thumb.wikimedia.org/wikipedia/commons/thumb/"
    good = {"title": "File:ok.jpg", "thumburl": base + "ok.jpg"}
    assert commons.download(good, tmp_path).read_bytes() == PNG
    bad = {"title": "File:no.jpg", "thumburl": base + "no.jpg"}
    with pytest.raises(PresentationError):
        commons.download(bad, tmp_path)
