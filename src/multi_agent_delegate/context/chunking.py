"""Line-numbered rendering and deterministic token-bounded chunking (Flow B: logs).

File text is untrusted data. Every content line is emitted as ``<n>| <text>`` so nothing inside a
file can start a line that looks like a block header, and characters that some tokenizers treat as
line breaks (``\\r``, ``\\v``, ``\\f``, ``\\x1c-\\x1e``, ``\\x85``, ``\\u2028``, ``\\u2029``) are
shown as ``\\uXXXX`` escapes. Nothing in the text is ever interpreted.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

from multi_agent_delegate.contracts import DelegateError, ErrorCode
from multi_agent_delegate.contracts.models import Evidence

from .tokens import DEFAULT_ESTIMATOR, TokenEstimator

_LINE_BREAK_LIKE = {chr(o): "\\u" + f"{o:04x}" for o in (0x0D, 0x0B, 0x0C, 0x1C, 0x1D, 0x1E, 0x85, 0x2028, 0x2029)}
_ESCAPES = str.maketrans(_LINE_BREAK_LIKE)

BlockKind = Literal["FILE", "CHUNK"]


def split_lines(text: str) -> list[str]:
    """Split on ``\\n`` only (matching how evidence line numbers are counted); a trailing ``\\r`` of
    each line (CRLF) is dropped and a final newline does not start a new line."""
    if not text:
        return []
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    return [ln[:-1] if ln.endswith("\r") else ln for ln in lines]


def render_block(
    kind: BlockKind,
    path: str,
    lines: Sequence[str],
    start_line: int,
    total_lines: int,
    sha256: str,
    *,
    truncated: bool = False,
    partial: bool = False,
) -> str:
    """Render ``lines`` (which start at ``start_line``) with a header and footer."""
    end_line = start_line + len(lines) - 1 if lines else start_line - 1
    rng = f"{start_line}-{end_line}" if lines else "0-0"
    flags = (" truncated=true" if truncated else "") + (" partial_line=true" if partial else "")
    head = f'<<<{kind} path="{path}" lines={rng} of={total_lines} sha256={sha256}{flags}>>>\n'
    body = "".join(f"{start_line + i}| {ln.translate(_ESCAPES)}\n" for i, ln in enumerate(lines))
    return f'{head}{body}<<<END {kind} path="{path}">>>\n'


@dataclass(frozen=True)
class Chunk:
    path: str
    start_line: int
    end_line: int
    #: Rendered, line-numbered block (what is handed to the model).
    text: str
    estimated_tokens: int
    #: SHA-256 of the full file bytes.
    content_sha256: str
    #: True if a single over-long line was split and this chunk holds only part of it.
    partial: bool = False

    @property
    def evidence(self) -> Evidence:
        return Evidence(
            path=self.path, start_line=self.start_line, end_line=self.end_line, content_sha256=self.content_sha256
        )


def largest_fitting(lo: int, hi: int, fits: Callable[[int], bool]) -> int:
    """Largest ``k`` in ``[lo, hi]`` with ``fits(k)`` (monotone), or ``lo - 1`` if none.
    Gallops from ``lo`` then bisects, so cost is proportional to the answer, not to ``hi``."""
    if lo > hi or not fits(lo):
        return lo - 1
    good, step = lo, 1
    while True:
        probe = min(hi, good + step)
        if probe == good:
            return good
        if fits(probe):
            good = probe
            step *= 2
        else:
            bad = probe
            break
    while bad - good > 1:
        mid = (good + bad) // 2
        if fits(mid):
            good = mid
        else:
            bad = mid
    return good


def iter_chunks(
    text: str,
    *,
    path: str,
    content_sha256: str,
    chunk_tokens: int,
    estimator: TokenEstimator = DEFAULT_ESTIMATOR,
    total_lines: int | None = None,
) -> Iterator[Chunk]:
    """Yield consecutive line-ranged chunks whose rendered form fits ``chunk_tokens``.

    Deterministic: the same input always yields the same chunks. Every line appears in exactly one
    chunk, except an over-long line which is split across several ``partial`` chunks that share its
    line number. Raises INVALID_INPUT if not even a one-character piece fits.
    """
    if chunk_tokens < 1:
        raise DelegateError(ErrorCode.INVALID_INPUT, "chunk_tokens must be >= 1")
    lines = split_lines(text)
    total = len(lines) if total_lines is None else total_lines
    n = len(lines)
    i = 0
    while i < n:

        def fits(k: int, i: int = i) -> bool:
            return estimator.estimate(render_block("CHUNK", path, lines[i : i + k], i + 1, total, content_sha256)) <= (
                chunk_tokens
            )

        k = largest_fitting(1, n - i, fits)
        if k >= 1:
            block = render_block("CHUNK", path, lines[i : i + k], i + 1, total, content_sha256)
            yield Chunk(path, i + 1, i + k, block, estimator.estimate(block), content_sha256)
            i += k
            continue
        yield from _split_long_line(lines[i], i + 1, path, total, content_sha256, chunk_tokens, estimator)
        i += 1


def _split_long_line(
    line: str, lineno: int, path: str, total: int, sha: str, chunk_tokens: int, estimator: TokenEstimator
) -> Iterator[Chunk]:
    pos = 0
    while True:

        def render(m: int, pos: int = pos) -> str:
            return render_block("CHUNK", path, [line[pos : pos + m]], lineno, total, sha, partial=True)

        m = largest_fitting(1, max(1, len(line) - pos), lambda m: estimator.estimate(render(m)) <= chunk_tokens)
        if m < 1:
            raise DelegateError(ErrorCode.INVALID_INPUT, "chunk_tokens too small for a chunk header")
        block = render(m)
        yield Chunk(path, lineno, lineno, block, estimator.estimate(block), sha, partial=True)
        pos += m
        if pos >= len(line):
            return
