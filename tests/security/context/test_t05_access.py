"""T05 and spec §7 security gates for the context builder.

"Before any file content is read" is proven by replacing ``safeio._raw_open`` (the only open
primitive in the package) with a recorder and asserting it was never called.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import pytest

from multi_agent_delegate.context import safeio
from multi_agent_delegate.contracts import DelegateError, ErrorCode

from ...unit.context.helpers import make_junction, make_symlink, req, write
from .conftest import BuilderFactory

OUTSIDE_MARKER = "TOP-SECRET-OUTSIDE-ROOT"


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record (and still perform) every open made by the context package."""
    calls: list[str] = []
    real = safeio._raw_open

    def spy(path: str, nofollow: bool) -> int:
        calls.append(path)
        return real(path, nofollow)

    monkeypatch.setattr(safeio, "_raw_open", spy)
    return calls


@pytest.fixture
def outside(tmp_path: Path) -> Path:
    d = tmp_path / "outside"
    d.mkdir()
    write(d, "loot.txt", OUTSIDE_MARKER + "\n")
    write(d, ".gitignore", "")
    return d


async def _denied(builder_call: Callable[[], object]) -> DelegateError:
    with pytest.raises(DelegateError) as ei:
        await builder_call()  # type: ignore[misc]
    assert ei.value.code is ErrorCode.ACCESS_DENIED
    return ei.value


MALICIOUS = [
    "../outside/loot.txt",
    "..\\outside\\loot.txt",
    "src/../../outside/loot.txt",
    "./../outside/loot.txt",
    "src/..\\..\\outside/loot.txt",
    "/etc/passwd",
    "\\outside\\loot.txt",
    "C:\\Windows\\win.ini",
    "C:/Windows/win.ini",
    "C:loot.txt",
    "\\\\server\\share\\loot.txt",
    "//server/share/loot.txt",
    "\\\\?\\C:\\Windows\\win.ini",
    "\\\\.\\C:\\Windows\\win.ini",
    "\\\\?\\UNC\\server\\share\\x",
    "//?/GLOBALROOT/Device/HarddiskVolume1/x",
    "a.txt\x00.png",
    "a.txt::$DATA",
    "a.txt:hidden",
    "src:ads/a.txt",
    "CON",
    "aux.txt",
    "src/NUL.py",
    "COM1",
    "lpt1.log",
    "a.txt.",
    "a.txt ",
    "src./a.txt",
    "src /a.txt",
    "a?.txt",
    "a*.txt",
]


@pytest.mark.parametrize("bad", MALICIOUS)
async def test_t05_malicious_paths_denied_before_any_read(
    make_builder: BuilderFactory, ws_root: Path, outside: Path, opened: list[str], bad: str
) -> None:
    write(ws_root, "a.txt", "fine\n")
    write(ws_root, "src/a.txt", "fine\n")
    b = make_builder()
    # The legit file sorts first; a single hostile path must still prevent ANY open.
    err = await _denied(lambda: b.build(req("a.txt", bad, validate=False), 10_000))
    assert opened == []
    assert str(ws_root) not in err.safe_message
    assert str(outside) not in err.safe_message


async def test_t05_junction_outside_root_denied_before_any_read(
    make_builder: BuilderFactory, ws_root: Path, outside: Path, opened: list[str]
) -> None:
    write(ws_root, "a.txt", "fine\n")
    make_junction(ws_root / "jx", outside)
    assert (ws_root / "jx").is_junction()
    await _denied(lambda: make_builder().build(req("a.txt", "jx/loot.txt"), 10_000))
    assert opened == []
    # following links does not help: the realpath escapes the root
    await _denied(lambda: make_builder(follow_symlinks=True).build(req("a.txt", "jx/loot.txt"), 10_000))
    assert opened == []


async def test_junction_inside_root_requires_follow(
    make_builder: BuilderFactory, ws_root: Path, opened: list[str]
) -> None:
    write(ws_root, "real/doc.txt", "inside\n")
    make_junction(ws_root / "alias", ws_root / "real")
    await _denied(lambda: make_builder().build(req("alias/doc.txt"), 10_000))
    bundle = await make_builder(follow_symlinks=True).build(req("alias/doc.txt"), 10_000)
    assert "1| inside" in bundle.content
    assert [e.path for e in bundle.evidence] == ["alias/doc.txt"]


async def test_junction_to_secret_dir_still_secret(
    make_builder: BuilderFactory, ws_root: Path, opened: list[str]
) -> None:
    write(ws_root, ".git/config", "[core]\n")
    make_junction(ws_root / "gitalias", ws_root / ".git")
    bundle = await make_builder(follow_symlinks=True).build(req("gitalias/config"), 10_000)
    assert [(o.path, o.reason) for o in bundle.omitted_items] == [("gitalias/config", "secret")]
    assert opened == []


async def test_symlink_file_outside_root_denied(
    make_builder: BuilderFactory, ws_root: Path, outside: Path, opened: list[str]
) -> None:
    make_symlink(ws_root / "link.txt", outside / "loot.txt")
    await _denied(lambda: make_builder().build(req("link.txt"), 10_000))
    await _denied(lambda: make_builder(follow_symlinks=True).build(req("link.txt"), 10_000))
    assert opened == []


async def test_symlink_dir_outside_root_denied(
    make_builder: BuilderFactory, ws_root: Path, outside: Path, opened: list[str]
) -> None:
    make_symlink(ws_root / "sl", outside, directory=True)
    await _denied(lambda: make_builder().build(req("sl/loot.txt"), 10_000))
    await _denied(lambda: make_builder(follow_symlinks=True).build(req("sl/loot.txt"), 10_000))
    assert opened == []


async def test_symlink_inside_root_only_with_follow(make_builder: BuilderFactory, ws_root: Path) -> None:
    write(ws_root, "target.txt", "target\n")
    make_symlink(ws_root / "alias.txt", ws_root / "target.txt")
    await _denied(lambda: make_builder().build(req("alias.txt"), 10_000))
    bundle = await make_builder(follow_symlinks=True).build(req("alias.txt", "target.txt"), 10_000)
    # same underlying file: included once, alias reported
    assert [e.path for e in bundle.evidence] == ["alias.txt"]
    assert [(o.path, o.reason) for o in bundle.omitted_items] == [("target.txt", "duplicate")]


async def test_symlink_to_secret_is_secret(make_builder: BuilderFactory, ws_root: Path, opened: list[str]) -> None:
    write(ws_root, ".env", "API_KEY=abc\n")
    make_symlink(ws_root / "notes.txt", ws_root / ".env")
    bundle = await make_builder(follow_symlinks=True).build(req("notes.txt"), 10_000)
    assert [(o.path, o.reason) for o in bundle.omitted_items] == [("notes.txt", "secret")]
    assert "API_KEY" not in bundle.content
    assert opened == []


async def test_dangling_symlink_is_missing(make_builder: BuilderFactory, ws_root: Path) -> None:
    make_symlink(ws_root / "dangling.txt", ws_root / "nowhere.txt")
    bundle = await make_builder(follow_symlinks=True).build(req("dangling.txt"), 10_000)
    assert [o.reason for o in bundle.omitted_items] == ["missing"]


async def test_root_itself_via_link_rejected(make_builder: BuilderFactory, ws_root: Path) -> None:
    make_junction(ws_root / "self", ws_root)
    with pytest.raises(DelegateError) as ei:
        await make_builder(follow_symlinks=True).build(req("self"), 10_000)
    assert ei.value.code is ErrorCode.ACCESS_DENIED


# ---------------------------------------------------------------- TOCTOU


async def test_file_swapped_between_lstat_and_open(
    make_builder: BuilderFactory, ws_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = write(ws_root, "a.txt", "original\n")
    impostor = write(ws_root, "impostor.tmp", "IMPOSTOR\n")  # same size
    real = safeio._raw_open

    def swap_then_open(path: str, nofollow: bool) -> int:
        if path.endswith("a.txt"):
            os.replace(impostor, target)
        return real(path, nofollow)

    monkeypatch.setattr(safeio, "_raw_open", swap_then_open)
    err = await _denied(lambda: make_builder().build(req("a.txt"), 10_000))
    assert "changed" in err.safe_message


async def test_file_grows_between_lstat_and_open(
    make_builder: BuilderFactory, ws_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = write(ws_root, "a.txt", "original\n")
    real = safeio._raw_open

    def grow_then_open(path: str, nofollow: bool) -> int:
        with open(target, "ab") as f:
            f.write(b"appended\n")
        return real(path, nofollow)

    monkeypatch.setattr(safeio, "_raw_open", grow_then_open)
    await _denied(lambda: make_builder().build(req("a.txt"), 10_000))


async def test_final_component_swapped_for_symlink(
    make_builder: BuilderFactory, ws_root: Path, outside: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = write(ws_root, "a.txt", "x" * len(OUTSIDE_MARKER + "\n"))
    probe = ws_root / "probe.lnk"
    make_symlink(probe, outside / "loot.txt")
    probe.unlink()
    real = safeio._raw_open

    def swap_then_open(path: str, nofollow: bool) -> int:
        target.unlink()
        os.symlink(outside / "loot.txt", target)
        return real(path, nofollow)

    monkeypatch.setattr(safeio, "_raw_open", swap_then_open)
    await _denied(lambda: make_builder().build(req("a.txt"), 10_000))


async def test_parent_dir_swapped_for_junction(
    make_builder: BuilderFactory, ws_root: Path, outside: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(ws_root, "sub/loot.txt", "x" * len(OUTSIDE_MARKER + "\n"))
    probe = ws_root / "probe"
    make_junction(probe, outside)
    os.rmdir(probe)
    real = safeio._raw_open
    leaked: list[bytes] = []

    def swap_then_open(path: str, nofollow: bool) -> int:
        os.rename(ws_root / "sub", ws_root / "sub_old")
        make_junction(ws_root / "sub", outside)
        fd = real(path, nofollow)
        leaked.append(b"opened")
        return fd

    monkeypatch.setattr(safeio, "_raw_open", swap_then_open)
    err = await _denied(lambda: make_builder().build(req("sub/loot.txt"), 10_000))
    assert "changed" in err.safe_message
    assert leaked == [b"opened"]  # the OS did open the outside file; identity check refused its content


async def test_swap_after_read_detected_by_reresolution(
    make_builder: BuilderFactory, ws_root: Path, outside: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(ws_root, "sub/a.txt", "inside\n")
    probe = ws_root / "probe"
    make_junction(probe, outside)
    os.rmdir(probe)
    real_read = safeio.read_checked

    def read_then_swap(*a: object, **kw: object) -> safeio.FileRead:
        fr = real_read(*a, **kw)  # type: ignore[arg-type]
        os.rename(ws_root / "sub", ws_root / "sub_old")
        make_junction(ws_root / "sub", outside)
        return fr

    from multi_agent_delegate.context import builder as builder_mod

    monkeypatch.setattr(builder_mod, "read_checked", read_then_swap)
    await _denied(lambda: make_builder().build(req("sub/a.txt"), 10_000))


async def test_file_shrinks_while_reading(
    make_builder: BuilderFactory, ws_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(ws_root, "a.txt", "x" * 100)
    real_read = os.read

    def short_read(fd: int, n: int) -> bytes:
        return real_read(fd, n)[:0]

    monkeypatch.setattr(safeio.os, "read", short_read)
    err = await _denied(lambda: make_builder().build(req("a.txt"), 10_000))
    assert "while reading" in err.safe_message


async def test_open_failure_maps_to_access_denied(
    make_builder: BuilderFactory, ws_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(ws_root, "a.txt", "x\n")

    def deny(path: str, nofollow: bool) -> int:
        raise PermissionError(13, "denied")

    monkeypatch.setattr(safeio, "_raw_open", deny)
    await _denied(lambda: make_builder().build(req("a.txt"), 10_000))


async def test_file_vanishes_before_open_is_missing(
    make_builder: BuilderFactory, ws_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(ws_root, "a.txt", "x\n")

    def gone(path: str, nofollow: bool) -> int:
        raise FileNotFoundError(2, "gone")

    monkeypatch.setattr(safeio, "_raw_open", gone)
    bundle = await make_builder().build(req("a.txt"), 10_000)
    assert [(o.reason, o.detail) for o in bundle.omitted_items] == [("missing", "file disappeared")]
    cf = await make_builder().chunk_file("ws", "a.txt", 100)
    assert cf.omitted is not None
    assert cf.omitted.reason == "missing"


# ---------------------------------------------------------------- secrets


SECRET_FILES = {
    ".env": "DB_PASSWORD=hunter2-secret-value",
    "config/.env.production": "TOKEN=prod-secret-value",
    "deploy/server.pem": "-----BEGIN PRIVATE KEY-----\nsecret-value\n",
    "home/.ssh/id_rsa": "secret-value",
    "aws/credentials": "secret-value",
    ".git/config": "secret-value",
    ".npmrc": "//registry/:_authToken=secret-value",
}


async def test_secrets_never_opened(make_builder: BuilderFactory, ws_root: Path, opened: list[str]) -> None:
    for rel, text in SECRET_FILES.items():
        write(ws_root, rel, text)
    write(ws_root, "app.py", "print('hi')\n")
    variants = [*SECRET_FILES, ".ENV", "CONFIG\\.env.production", "./home//.ssh/id_rsa"]
    bundle = await make_builder().build(req(*variants, "app.py"), 10_000)
    assert "secret-value" not in bundle.content
    assert set(bundle.file_hashes) == {"app.py"}
    secret_items = [o for o in bundle.omitted_items if o.reason == "secret"]
    assert len(secret_items) == len(set(variants) - {"./home//.ssh/id_rsa"})  # that one normalises to a dup
    assert len(opened) == 1  # only app.py (no .gitignore present)
    assert opened[0].endswith("app.py")


def _short_name(path: Path) -> str | None:
    if os.name != "nt":
        return None
    import ctypes

    buf = ctypes.create_unicode_buffer(1024)
    n = ctypes.windll.kernel32.GetShortPathNameW(str(path), buf, 1024)  # type: ignore[attr-defined]
    return os.path.basename(buf.value) if n else None


async def test_secret_via_8dot3_short_name(make_builder: BuilderFactory, ws_root: Path, opened: list[str]) -> None:
    p = write(ws_root, "my_credentials_store.json", '{"k": "secret-value"}')
    short = _short_name(p)
    if not short or short == p.name:
        pytest.skip("8.3 short names are disabled on this volume")
    bundle = await make_builder().build(req(short), 10_000)
    assert [o.reason for o in bundle.omitted_items] == ["secret"]
    assert opened == []


async def test_hostile_gitignore_cannot_break_or_grant(
    make_builder: BuilderFactory, ws_root: Path, outside: Path
) -> None:
    write(ws_root, ".gitignore", "!.env\n!**\n[\n")
    write(ws_root, ".env", "secret-value")
    write(ws_root, "ok.txt", "ok\n")
    (outside / ".gitignore").write_text("*\n")
    (ws_root / "d").mkdir()
    make_symlink(ws_root / "d" / ".gitignore", outside / ".gitignore")
    write(ws_root, "d/ok2.txt", "ok2\n")
    bundle = await make_builder().build(req(".env", "ok.txt", "d/ok2.txt"), 10_000)
    assert [(o.path, o.reason) for o in bundle.omitted_items] == [(".env", "secret")]
    # a .gitignore that is itself a link is not honoured (and does not abort the build)
    assert set(bundle.file_hashes) == {"ok.txt", "d/ok2.txt"}
