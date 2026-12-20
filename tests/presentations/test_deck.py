from __future__ import annotations

from openjarvis.presentations import Deck, Picture, Slide, Source


def _slide(**kw) -> Slide:
    base = dict(heading="H", bullets=["a b"], notes="n", image_terms=["x"])
    base.update(kw)
    return Slide(**base)


def test_trimmed_caps_bullets_and_words() -> None:
    bullets = [" ".join(f"w{i}_{j}" for j in range(15)) for i in range(6)]
    slide = _slide(bullets=bullets).trimmed()
    assert len(slide.bullets) <= 4
    assert sum(len(b.split()) for b in slide.bullets) <= 40
    assert all(b.strip() for b in slide.bullets)
    assert slide.heading == "H"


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
