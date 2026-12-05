"""Locale-aware greeting helpers with non-ASCII identifiers and data (synthetic eval fixture)."""

from __future__ import annotations

import unicodedata

GRÜSSE = {
    "de": "Grüß Gott",
    "ja": "こんにちは",
    "pl": "Dzień dobry",
    "el": "Καλημέρα",
}


def grüßen(sprache: str, name: str) -> str:
    """Return a greeting in ``sprache``; unknown languages fall back to English."""
    gruß = GRÜSSE.get(sprache, "Hello")
    return f"{gruß}, {name}! 👋"


def normalisieren(text: str) -> str:
    """NFC-normalise so that composed and decomposed forms compare equal."""
    return unicodedata.normalize("NFC", text)


def länge_in_bytes(text: str) -> int:
    """UTF-8 encoded length, which differs from len() for non-ASCII text."""
    return len(text.encode("utf-8"))
