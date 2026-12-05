"""Token estimation used when no provider tokenizer is available (spec §7).

The default is deliberately conservative: one token per three characters, rounded up. Real
tokenizers for code and English usually yield fewer tokens, so budgets computed with it err on
the side of supplying less context, never more.
"""

from __future__ import annotations

import math
from typing import Protocol, runtime_checkable


@runtime_checkable
class TokenEstimator(Protocol):
    """Estimates how many tokens ``text`` occupies. Must be deterministic and monotone: appending
    characters never lowers the estimate."""

    def estimate(self, text: str) -> int: ...


class CharRatioEstimator:
    """``ceil(len(text) / chars_per_token)``. Sub-additive, so the estimate of a concatenation never
    exceeds the sum of the parts' estimates."""

    def __init__(self, chars_per_token: float = 3.0) -> None:
        if not chars_per_token > 0:
            raise ValueError("chars_per_token must be > 0")
        self.chars_per_token = chars_per_token

    def estimate(self, text: str) -> int:
        return math.ceil(len(text) / self.chars_per_token)


DEFAULT_ESTIMATOR: TokenEstimator = CharRatioEstimator()
