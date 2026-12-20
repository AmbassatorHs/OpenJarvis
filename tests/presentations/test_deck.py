from __future__ import annotations

from openjarvis.presentations import Deck, Picture, Slide, Source


def _slide(**kw) -> Slide:
    base = dict(heading="H", bullets=["a b"], notes="n", image_terms=["x"])
    base.update(kw)
    return Slide(**base)


def _sentence(prefix: str, n: int) -> str:
    return " ".join(f"{prefix}{i}" for i in range(n)) + "."


def test_trimmed_caps_bullets_and_words() -> None:
    bullets = [_sentence(f"w{i}_", 10) for i in range(6)]
    slide = _slide(bullets=bullets).trimmed()
    assert slide.bullets == bullets[:4]
    assert slide.heading == "H"


def test_trimmed_cuts_at_a_sentence_boundary() -> None:
    first = _sentence("a", 20) + " " + _sentence("b", 20)
    second = _sentence("c", 15) + " " + _sentence("d", 10)
    slide = _slide(bullets=[first, second, _sentence("e", 3)]).trimmed()
    assert slide.bullets == [first, _sentence("c", 15)]


def test_trimmed_drops_a_whole_trailing_sentence() -> None:
    first = _sentence("a", 50)
    slide = _slide(bullets=[first, _sentence("b", 12), _sentence("c", 5)]).trimmed()
    assert slide.bullets == [first]


def test_trimmed_cuts_mid_sentence_only_when_one_sentence_is_too_long() -> None:
    slide = _slide(bullets=[_sentence("a", 70), "Next."]).trimmed()
    expected = " ".join(f"a{i}" for i in range(60)) + "…"
    assert slide.bullets == [expected]


def test_trimmed_keeps_full_sentences_under_budget() -> None:
    bullets = [
        "Greenhouse gases trap heat that would otherwise escape to space.",
        "Burning coal, oil and gas has raised carbon dioxide by half since 1850.",
    ]
    assert _slide(bullets=bullets).trimmed().bullets == bullets


def test_build_spec_shape() -> None:
    pic = Picture(path="/tmp/a.jpg", credit="Someone / CC BY")
    deck = Deck(
        title="Global warming",
        subtitle="What and why",
        slides=[_slide(picture=pic), _slide(heading="H2")],
        closing=_slide(heading="Thanks"),
        sources=[Source("https://climate.nasa.gov/x", "NASA Climate", "text")],
        sources_heading="Sources",
    )
    spec = deck.to_build_spec()
    assert set(spec) == {
        "title",
        "subtitle",
        "slides",
        "closing",
        "sources",
        "sources_heading",
    }
    assert spec["sources"] == ["NASA Climate — climate.nasa.gov"]
    assert spec["sources_heading"] == "Sources"
    assert spec["slides"][0]["picture"] == {
        "path": "/tmp/a.jpg",
        "credit": "Someone / CC BY",
    }
    assert spec["slides"][1]["picture"] is None
    assert set(spec["slides"][0]) == {"heading", "bullets", "notes", "picture"}
    assert spec["closing"]["heading"] == "Thanks"


def test_sources_one_line_per_domain() -> None:
    deck = Deck(
        title="T",
        subtitle="",
        slides=[_slide()],
        closing=_slide(),
        sources=[
            Source("https://www.nasa.gov/a", "Global warming", "t"),
            Source("https://nasa.gov/b", "Climate basics", "t"),
            Source("https://www.britannica.com/x", "Greenhouse effect", "t"),
            Source("https://ipcc.ch/r", "ipcc.ch", "t"),
        ],
    )
    assert deck.to_build_spec()["sources"] == [
        "Global warming — nasa.gov",
        "Greenhouse effect — britannica.com",
        "ipcc.ch",
    ]


def test_source_without_domain_has_no_dangling_dash() -> None:
    deck = Deck(
        title="T",
        subtitle="",
        slides=[_slide()],
        closing=_slide(),
        sources=[
            Source("", "The Causes of Climate Change", "t"),
            Source("", "", "t"),
        ],
    )
    assert deck.to_build_spec()["sources"] == ["The Causes of Climate Change"]
