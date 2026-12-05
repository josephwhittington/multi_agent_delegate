from __future__ import annotations

import os

import pytest

from multi_agent_delegate.context import GitignoreMatcher, match_patterns, parse_gitignore
from multi_agent_delegate.contracts.config import DEFAULT_SECRET_PATTERNS


@pytest.mark.parametrize(
    "path",
    [
        ".env",
        ".ENV",
        "sub/.env",
        ".env.local",
        "config/.env.production",
        "certs/server.pem",
        "keys/Deploy.KEY",
        "id_rsa",
        "home/.ssh/id_rsa.pub",
        "id_ed25519",
        "aws/credentials",
        "my_credentials.json",
        "app/secrets.yaml",
        "SECRET_SAUCE/notes.md",
        ".npmrc",
        ".pypirc",
        ".netrc",
        "vault.kdbx",
        ".git/config",
        "vendor/x/.git/HEAD",
        "cert.p12",
        "cert.pfx",
        ".env/inside.txt",
    ],
)
def test_default_secret_patterns_match(path: str) -> None:
    assert match_patterns(DEFAULT_SECRET_PATTERNS, path) is not None


@pytest.mark.parametrize(
    "path",
    ["src/app.py", "README.md", "environment.py", "keyboard.py", "docs/pemberton.txt", ".github/workflows/ci.yml"],
)
def test_default_secret_patterns_do_not_overmatch(path: str) -> None:
    assert match_patterns(DEFAULT_SECRET_PATTERNS, path) is None


def test_match_patterns_backslash_and_empty() -> None:
    assert match_patterns(["vendor\\**"], "vendor/a.py") == "vendor\\**"
    assert match_patterns(["", "/"], "a.py") is None


# ---------------------------------------------------------------- gitignore


def matcher(files: dict[str, str]) -> GitignoreMatcher:
    return GitignoreMatcher(lambda d: files.get(d))


@pytest.mark.parametrize(
    ("rules", "path", "ignored"),
    [
        ("*.log", "a.log", True),
        ("*.log", "deep/dir/a.log", True),
        ("*.log", "a.log.txt", False),
        ("/root.txt", "root.txt", True),
        ("/root.txt", "sub/root.txt", False),
        ("build/", "build/x.js", True),
        ("build/", "src/build/x.js", True),
        ("build/", "build", False),  # dir-only rule never matches a file
        ("doc/*.txt", "doc/a.txt", True),
        ("doc/*.txt", "doc/sub/a.txt", False),
        ("doc/*.txt", "x/doc/a.txt", False),  # containing '/' anchors
        ("**/logs", "a/b/logs/x", True),
        ("**/logs/*.txt", "logs/x.txt", True),
        ("a/**/b", "a/b", True),
        ("a/**/b", "a/x/y/b", True),
        ("abc/**", "abc/d/e", True),
        ("abc/**", "abc", False),
        ("fil?.txt", "file.txt", True),
        ("fil?.txt", "fil/.txt", False),
        ("[abc].txt", "b.txt", True),
        ("[!abc].txt", "b.txt", False),
        ("[!abc].txt", "d.txt", True),
        ("[^abc].txt", "d.txt", True),
        ("[abc.txt", "[abc.txt", True),  # unterminated class is literal
        ("\\#hash", "#hash", True),
        ("\\!bang", "!bang", True),
        ("# comment", "# comment", False),
        ("trail   ", "trail", True),
        ("sp\\ ", "sp ", True),
        ("*.log\n!keep.log", "keep.log", False),
        ("*.log\n!keep.log", "drop.log", True),
        ("logs/\n!logs/keep.txt", "logs/keep.txt", True),  # cannot re-include under an ignored dir
        ("/", "x", False),
        ("!", "x", False),
    ],
)
def test_gitignore_rules(rules: str, path: str, ignored: bool) -> None:
    assert matcher({"": rules}).is_ignored(path) is ignored


def test_nested_gitignore_precedence() -> None:
    m = matcher({"": "*.txt\n", "sub": "!keep.txt\nlocal.md\n"})
    assert m.is_ignored("a.txt")
    assert m.is_ignored("sub/a.txt")
    assert not m.is_ignored("sub/keep.txt")
    assert m.is_ignored("sub/local.md")
    assert not m.is_ignored("local.md")  # sub/.gitignore only applies below sub/


def test_gitignore_loader_called_once_per_dir() -> None:
    calls: list[str] = []

    def load(d: str) -> str | None:
        calls.append(d)
        return None

    m = GitignoreMatcher(load)
    m.is_ignored("a/b/c.txt")
    m.is_ignored("a/b/d.txt")
    assert sorted(calls) == ["", "a", "a/b"]


def test_parse_gitignore_skips_bad_regex() -> None:
    assert parse_gitignore("[z-a]\nok\n")[0].regex.pattern == "ok"


@pytest.mark.skipif(os.name != "nt", reason="git core.ignorecase is the Windows default")
def test_gitignore_case_insensitive_on_windows() -> None:
    assert matcher({"": "*.LOG"}).is_ignored("a.log")
