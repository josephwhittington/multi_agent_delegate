from __future__ import annotations

import hashlib
import itertools
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from multi_agent_delegate.context import CharRatioEstimator, iter_chunks, render_block, split_lines
from multi_agent_delegate.context.chunking import largest_fitting
from multi_agent_delegate.contracts import DelegateError, ErrorCode

from .conftest import BuilderFactory
from .helpers import write

SHA = "0" * 64
EST = CharRatioEstimator()


def test_tokens_default_and_validation() -> None:
    assert EST.estimate("") == 0
    assert EST.estimate("abc") == 1
    assert EST.estimate("abcd") == 2
    assert CharRatioEstimator(4).estimate("abcd") == 1
    with pytest.raises(ValueError, match="chars_per_token"):
        CharRatioEstimator(0)


@pytest.mark.parametrize(
    ("text", "lines"),
    [("", []), ("a", ["a"]), ("a\n", ["a"]), ("a\r\nb", ["a", "b"]), ("\n\n", ["", ""]), ("a\rb\n", ["a\rb"])],
)
def test_split_lines(text: str, lines: list[str]) -> None:
    assert split_lines(text) == lines


def test_render_block_shapes() -> None:
    b = render_block("CHUNK", "x.log", ["a", "b"], 5, 10, SHA, truncated=True, partial=True)
    assert b.splitlines() == [
        f'<<<CHUNK path="x.log" lines=5-6 of=10 sha256={SHA} truncated=true partial_line=true>>>',
        "5| a",
        "6| b",
        '<<<END CHUNK path="x.log">>>',
    ]


def test_largest_fitting() -> None:
    assert largest_fitting(1, 100, lambda k: k <= 37) == 37
    assert largest_fitting(1, 100, lambda k: True) == 100
    assert largest_fitting(1, 100, lambda k: False) == 0
    assert largest_fitting(3, 2, lambda k: True) == 2


def _text(n: int) -> str:
    return "".join(f"2026-12-05 ERROR worker {i}: something failed\n" for i in range(n))


def test_iter_chunks_cover_all_lines_in_order() -> None:
    text = _text(200)
    chunks = list(iter_chunks(text, path="app.log", content_sha256=SHA, chunk_tokens=300))
    assert len(chunks) > 1
    assert chunks[0].start_line == 1
    assert chunks[-1].end_line == 200
    for a, b in itertools.pairwise(chunks):
        assert b.start_line == a.end_line + 1
    assert all(c.estimated_tokens <= 300 for c in chunks)
    assert all(c.estimated_tokens == EST.estimate(c.text) for c in chunks)
    assert chunks[3].evidence.start_line == chunks[3].start_line
    # deterministic
    again = list(iter_chunks(text, path="app.log", content_sha256=SHA, chunk_tokens=300))
    assert again == chunks


def test_iter_chunks_long_line_split_into_partials() -> None:
    text = "short\n" + "x" * 2000 + "\nend\n"
    chunks = list(iter_chunks(text, path="a.log", content_sha256=SHA, chunk_tokens=120))
    partial = [c for c in chunks if c.partial]
    assert len(partial) > 1
    assert {(c.start_line, c.end_line) for c in partial} == {(2, 2)}
    assert all(c.estimated_tokens <= 120 for c in chunks)
    body = "".join(c.text.splitlines()[1][len("2| ") :] for c in partial)
    assert body == "x" * 2000
    assert chunks[-1].end_line == 3


def test_iter_chunks_empty_line_too_big_and_bad_budget() -> None:
    assert list(iter_chunks("", path="a", content_sha256=SHA, chunk_tokens=50)) == []
    with pytest.raises(DelegateError) as ei:
        list(iter_chunks("a\n", path="a", content_sha256=SHA, chunk_tokens=5))
    assert ei.value.code is ErrorCode.INVALID_INPUT
    with pytest.raises(DelegateError):
        list(iter_chunks("a\n", path="a", content_sha256=SHA, chunk_tokens=0))


@settings(max_examples=60, deadline=None)
@given(
    lines=st.lists(st.text(alphabet=st.characters(blacklist_characters="\n"), max_size=300), max_size=40),
    budget=st.integers(min_value=60, max_value=600),
)
def test_property_chunks_within_budget_and_complete(lines: list[str], budget: int) -> None:
    text = "".join(ln + "\n" for ln in lines)
    chunks = list(iter_chunks(text, path="p.log", content_sha256=SHA, chunk_tokens=budget))
    assert all(EST.estimate(c.text) <= budget for c in chunks)
    covered = sorted({ln for c in chunks for ln in range(c.start_line, c.end_line + 1)})
    assert covered == list(range(1, len(split_lines(text)) + 1))


# ---------------------------------------------------------------- chunk_file (Flow B)


async def test_chunk_file(make_builder: BuilderFactory, ws_root: Path) -> None:
    data = _text(100).encode()
    write(ws_root, "logs/app.log", data)
    cf = await make_builder().chunk_file("ws", "logs\\app.log", 200)
    assert cf.path == "logs/app.log"
    assert cf.omitted is None
    assert cf.total_lines == 100
    assert cf.content_sha256 == hashlib.sha256(data).hexdigest()
    assert cf.chunks[-1].end_line == 100
    assert all(c.content_sha256 == cf.content_sha256 for c in cf.chunks)


async def test_chunk_file_truncated_and_omissions(make_builder: BuilderFactory, ws_root: Path) -> None:
    write(ws_root, "app.log", _text(100))
    b = make_builder()
    cf = await b.chunk_file("ws", "app.log", 200, max_bytes=500)
    assert cf.omitted is not None
    assert cf.omitted.reason == "truncated"
    assert f"lines 1-{cf.chunks[-1].end_line} of 100" in cf.omitted.detail

    write(ws_root, ".env", "A=1")
    write(ws_root, "x.bin", b"\x00\x01")
    write(ws_root, ".gitignore", "ign.log\n")
    write(ws_root, "ign.log", "x")
    for path, reason in [(".env", "secret"), ("x.bin", "binary"), ("nope.log", "missing"), ("ign.log", "ignored")]:
        cf = await b.chunk_file("ws", path, 200)
        assert cf.chunks == ()
        assert cf.omitted is not None
        assert cf.omitted.reason == reason

    with pytest.raises(DelegateError) as ei:
        await b.chunk_file("ws", "app.log", 0)
    assert ei.value.code is ErrorCode.INVALID_INPUT
    with pytest.raises(DelegateError) as ei:
        await b.chunk_file("ws", "../x.log", 200)
    assert ei.value.code is ErrorCode.ACCESS_DENIED
