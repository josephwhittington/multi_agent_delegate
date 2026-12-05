"""Small text utilities used as test-generation targets (synthetic eval fixture)."""

from __future__ import annotations

import re
from collections import Counter


def word_count(text: str) -> int:
    """Number of whitespace-separated words. Runs of whitespace count as one separator."""
    return len(text.split())


def top_words(text: str, n: int) -> list[tuple[str, int]]:
    """The ``n`` most frequent lower-cased words. Ties are broken alphabetically."""
    counts = Counter(w.lower() for w in re.findall(r"[A-Za-z']+", text))
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def chunk(items: list[int], size: int) -> list[list[int]]:
    """Split ``items`` into consecutive chunks of ``size``; the last chunk may be shorter."""
    if size <= 0:
        raise ValueError("size must be positive")
    return [items[i : i + size] for i in range(0, len(items), size)]


def slugify(title: str) -> str:
    """Lower-case, keep ASCII letters and digits, join words with single hyphens."""
    words = re.findall(r"[a-z0-9]+", title.lower())
    return "-".join(words)


def is_palindrome(s: str) -> bool:
    """True if ``s`` reads the same backwards, ignoring case and non-alphanumerics."""
    cleaned = [c.casefold() for c in s if c.isalnum()]
    return cleaned == cleaned[::-1]
