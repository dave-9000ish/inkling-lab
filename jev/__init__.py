"""Jev-compatible System 1 decision client for local Clef-Flash / Laya."""

from .client import DecisionResponse, JevClient, choice, noul, score
from .presets import (
    BLUESKY_IMAGE_QUESTIONS,
    BLUESKY_TRIAGE_QUESTIONS,
    SIGNAL_ROUTER_QUESTIONS,
    bluesky_questions,
)

__all__ = [
    "JevClient",
    "DecisionResponse",
    "choice",
    "noul",
    "score",
    "SIGNAL_ROUTER_QUESTIONS",
    "BLUESKY_TRIAGE_QUESTIONS",
    "BLUESKY_IMAGE_QUESTIONS",
    "bluesky_questions",
]
