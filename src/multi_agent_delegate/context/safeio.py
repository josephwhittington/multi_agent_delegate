"""Identity-checked file reads (spec §7: "recheck path and file identity when opening").

Sequence: the caller ``lstat``s every component (``paths.resolve_path``), then ``read_checked``
opens the file, ``fstat``s the descriptor and requires (st_dev, st_ino, st_size) to equal the
pre-open identity. The caller re-resolves the path afterwards. See docs/context.md for the
residual race.

All opens in the context package go through ``_raw_open`` so tests can prove that no file is
opened before authorization completes.
"""

from __future__ import annotations

import hashlib
import os
import stat
from dataclasses import dataclass

from multi_agent_delegate.contracts import DelegateError, ErrorCode

from .paths import FileIdentity

READ_BLOCK = 64 * 1024
BINARY_SNIFF_BYTES = 8 * 1024

_BASE_FLAGS = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOINHERIT", 0) | getattr(os, "O_CLOEXEC", 0)


def _raw_open(path: str, nofollow: bool) -> int:
    flags = _BASE_FLAGS
    if nofollow:
        flags |= getattr(os, "O_NOFOLLOW", 0)  # POSIX only; Windows relies on the identity check
    return os.open(path, flags)


@dataclass(frozen=True)
class FileRead:
    #: First ``cap`` bytes of the file.
    prefix: bytes
    #: First ``BINARY_SNIFF_BYTES`` bytes (independent of ``cap``).
    head: bytes
    size: int
    #: SHA-256 of the full file bytes (``size`` bytes).
    sha256: str
    #: Number of lines in the full file (a final line without ``\n`` counts).
    total_lines: int

    @property
    def truncated(self) -> bool:
        return len(self.prefix) < self.size


def read_checked(path: str, expected: FileIdentity, cap: int, *, nofollow: bool, label: str) -> FileRead:
    """Open ``path``, verify its identity, stream the whole file (hash + line count) and keep the
    first ``cap`` bytes. Raises ACCESS_DENIED on identity mismatch or if the file shrinks while
    being read; FileNotFoundError/other OSError from ``open`` propagate to the caller."""
    fd = _raw_open(path, nofollow)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or FileIdentity.of(st) != expected:
            raise DelegateError(ErrorCode.ACCESS_DENIED, f"file changed between check and open: {label!r}")
        h = hashlib.sha256()
        kept = bytearray()
        head = bytearray()
        remaining = st.st_size
        newlines = 0
        last = b""
        while remaining > 0:
            block = os.read(fd, min(READ_BLOCK, remaining))
            if not block:
                raise DelegateError(ErrorCode.ACCESS_DENIED, f"file changed while reading: {label!r}")
            remaining -= len(block)
            h.update(block)
            newlines += block.count(b"\n")
            last = block[-1:]
            if len(kept) < cap:
                kept += block[: cap - len(kept)]
            if len(head) < BINARY_SNIFF_BYTES:
                head += block[: BINARY_SNIFF_BYTES - len(head)]
        total_lines = newlines + (1 if st.st_size and last != b"\n" else 0)
        return FileRead(bytes(kept), bytes(head), st.st_size, h.hexdigest(), total_lines)
    finally:
        os.close(fd)


def decode_prefix(fr: FileRead) -> str | None:
    """UTF-8 text of the kept prefix, or ``None`` if the file looks binary.

    A truncated prefix is cut back to the last complete line when it contains one, otherwise to the
    last complete UTF-8 character. A leading BOM is dropped.
    """
    if b"\x00" in fr.head:
        return None
    data = fr.prefix
    if fr.truncated:
        nl = data.rfind(b"\n")
        if nl >= 0:
            data = data[: nl + 1]
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        if not (fr.truncated and e.reason == "unexpected end of data" and e.start >= len(data) - 3):
            return None
        try:
            text = data[: e.start].decode("utf-8")
        except UnicodeDecodeError:  # pragma: no cover - defensive: start already marks the boundary
            return None
    return text.removeprefix("﻿")
