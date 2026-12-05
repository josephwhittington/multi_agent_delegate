"""Secret/deny pattern matching and a basic ``.gitignore`` evaluator.

Secret and deny patterns are ``fnmatch`` globs matched case-insensitively against every
``/``-boundary suffix of the normalised relative path (so ``.git/**`` also hits
``sub/.git/config``) and against every single component (so ``.env`` also hits ``.env/x``). Case
folding is applied on every platform: over-matching a secret is the safe failure.

Ignore rules only ever *remove* files from context; they are never consulted to grant access.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase


def _candidates(rel: str) -> set[str]:
    parts = rel.casefold().split("/")
    return {"/".join(parts[i:]) for i in range(len(parts))} | set(parts)


def match_patterns(patterns: Iterable[str], rel: str) -> str | None:
    """Return the first pattern matching ``rel`` (normalised ``a/b`` path), else ``None``."""
    cands = _candidates(rel)
    for pat in patterns:
        p = pat.replace("\\", "/").casefold().strip("/")
        if p and any(fnmatchcase(c, p) for c in cands):
            return pat
    return None


# ---------------------------------------------------------------- gitignore


_IGNORECASE = re.IGNORECASE if os.name == "nt" else 0


def _glob_to_regex(pat: str) -> str:
    out: list[str] = []
    i, n = 0, len(pat)
    while i < n:
        c = pat[i]
        if pat.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pat.startswith("/**", i) and i + 3 == n:
            out.append("/.*")
            i += 3
        elif pat.startswith("**", i):
            out.append(".*")
            i += 2
        elif c == "*":
            out.append("[^/]*")
            i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        elif c == "[":
            j = pat.find("]", i + 2)
            if j == -1:
                out.append(re.escape(c))
                i += 1
            else:
                body = pat[i + 1 : j]
                neg = body[:1] in ("!", "^")
                if neg:
                    body = body[1:]
                body = body.replace("\\", "\\\\")
                out.append(f"[{'^' if neg else ''}{body}]")
                i = j + 1
        elif c == "\\" and i + 1 < n:
            out.append(re.escape(pat[i + 1]))
            i += 2
        else:
            out.append(re.escape(c))
            i += 1
    return "".join(out)


@dataclass(frozen=True)
class GitignoreRule:
    regex: re.Pattern[str]
    negate: bool
    dir_only: bool
    anchored: bool


def parse_gitignore(text: str) -> list[GitignoreRule]:
    """Parse the common subset of gitignore syntax: comments, ``!`` negation, ``\\`` escapes,
    trailing ``/`` (directory-only), anchoring by a ``/``, ``*``, ``?``, ``[...]`` and ``**``."""
    rules: list[GitignoreRule] = []
    for raw in text.splitlines():
        line = raw
        if not line or line.startswith("#"):
            continue
        while line.endswith(" ") and not line.endswith("\\ "):
            line = line[:-1]
        negate = line.startswith("!")
        if negate:
            line = line[1:]
        dir_only = line.endswith("/")
        line = line.rstrip("/")
        if not line:
            continue
        anchored = "/" in line
        line = line.lstrip("/")
        try:
            regex = re.compile(_glob_to_regex(line), _IGNORECASE)
        except re.error:
            continue  # malformed character class: git ignores such lines too
        rules.append(GitignoreRule(regex, negate, dir_only, anchored))
    return rules


class GitignoreMatcher:
    """Evaluates ``.gitignore`` files from the root down to the file's directory.

    ``loader(dir_rel)`` returns the text of ``<dir_rel>/.gitignore`` (``""`` = root) or ``None``.
    Deeper files take precedence; within a file the last matching rule wins; a file under an
    ignored directory is ignored (git cannot re-include it either). ``.git/info/exclude`` and
    global excludes are not consulted.
    """

    def __init__(self, loader: Callable[[str], str | None]) -> None:
        self._loader = loader
        self._cache: dict[str, list[GitignoreRule]] = {}

    def _rules(self, dir_rel: str) -> list[GitignoreRule]:
        if dir_rel not in self._cache:
            text = self._loader(dir_rel)
            self._cache[dir_rel] = parse_gitignore(text) if text else []
        return self._cache[dir_rel]

    def _match(self, parts: list[str], is_dir: bool) -> bool:
        verdict = False
        for depth in range(len(parts)):
            base = "/".join(parts[:depth])
            sub = "/".join(parts[depth:])
            name = parts[-1]
            for rule in self._rules(base):
                if rule.dir_only and not is_dir:
                    continue
                if rule.regex.fullmatch(sub if rule.anchored else name):
                    verdict = not rule.negate
        return verdict

    def is_ignored(self, rel: str) -> bool:
        parts = rel.split("/")
        return any(self._match(parts[:k], is_dir=k < len(parts)) for k in range(1, len(parts) + 1))
