"""Jarvis presentations: research a topic, write slides, build an Impress file."""

from __future__ import annotations

from openjarvis.presentations.deck import (
    Deck,
    Note,
    Outline,
    Picture,
    PresentationError,
    Slide,
    SlidePlan,
    Source,
)
from openjarvis.presentations.llm import StageLLM
from openjarvis.presentations.pipeline import Result, make_presentation

__all__ = [
    "Deck",
    "Note",
    "Outline",
    "Picture",
    "PresentationError",
    "Result",
    "Slide",
    "SlidePlan",
    "Source",
    "StageLLM",
    "make_presentation",
]
