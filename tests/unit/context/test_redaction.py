from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from multi_agent_delegate.context import REDACTION_RULES, redact

# Synthetic, non-functional credentials built at runtime so no scanner flags this file.
GH = "ghp_" + "A1b2C3d4E5" * 4
GH_PAT = "github_pat_" + "11ABCDEFG0" * 3
GL = "glpat-" + "x1Y2z3W4v5U6t7S8r9Q0"
SLACK = "xoxb-" + "123456789012-1234567890123-AbCdEfGhIjKlMnOpQrStUvWx"
AWS = "AKIA" + "IOSFODNN7EXAMPLE"
JWT = "eyJhbGciOiJIUzI1NiJ9." + "eyJzdWIiOiIxMjM0NTY3ODkwIn0." + "dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
PEM = "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA7\nabc+/=\n-----END RSA PRIVATE KEY-----"
SECRET_VALUE = "Sup3r-S3cret!"


@pytest.mark.parametrize(
    ("text", "secret", "kind"),
    [
        (f"key:\n{PEM}\nafter", "MIIEowIBAAKCAQEA7", "private_key"),
        ("-----BEGIN PRIVATE KEY-----\nAAAA\n-----END PRIVATE KEY-----", "AAAA", "private_key"),
        ("-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaA\n", "b3BlbnNzaA", "private_key"),  # unterminated
        ("-----BEGIN PGP PRIVATE KEY BLOCK-----\nlQOYBF\n-----END PGP PRIVATE KEY BLOCK-----", "lQOYBF", "private_key"),
        (f"id={AWS} region", AWS, "aws_access_key"),
        (f"push with {GH}", GH, "github_token"),
        (f"pat {GH_PAT}", GH_PAT, "github_token"),
        (f"token: {GL}", GL, "gitlab_token"),
        (f"slack {SLACK}", SLACK, "slack_token"),
        ("hook https://hooks.slack.com/services/T000/B000/XXXXXXXX", "T000/B000/XXXXXXXX", "slack_webhook"),
        ("Authorization: Bearer abc123def456ghi789", "abc123def456ghi789", "bearer_token"),
        ("Authorization: token 0123456789abcdef", "0123456789abcdef", "bearer_token"),
        ("Authorization: Basic dXNlcjpwYXNzd29yZDE=", "dXNlcjpwYXNzd29yZDE=", "bearer_token"),
        (f"password={SECRET_VALUE}", SECRET_VALUE, "secret"),
        (f"DB_PASSWORD = '{SECRET_VALUE}'", SECRET_VALUE, "secret"),
        (f'"password": "{SECRET_VALUE}"', SECRET_VALUE, "secret"),
        (f"secret: {SECRET_VALUE}", SECRET_VALUE, "secret"),
        (f"api_key={SECRET_VALUE}&x=1", SECRET_VALUE, "secret"),
        (f"API-KEY: {SECRET_VALUE}", SECRET_VALUE, "secret"),
        (f"aws_secret_access_key={SECRET_VALUE}", SECRET_VALUE, "secret"),
        (f"client_secret={SECRET_VALUE}", SECRET_VALUE, "secret"),
        (f"postgres://admin:{SECRET_VALUE}@db.local:5432/app", SECRET_VALUE, "password"),
        (f"Server=db;User Id=sa;Password={SECRET_VALUE};", SECRET_VALUE, "secret"),
        (f"session {JWT} end", JWT, "jwt"),
    ],
)
def test_no_false_negatives(text: str, secret: str, kind: str) -> None:
    out, n = redact(text)
    assert secret not in out
    assert n >= 1
    assert f"[REDACTED:{kind}]" in out


def test_context_is_preserved() -> None:
    out, n = redact(f"user=bob password={SECRET_VALUE} host=x")
    assert out == "user=bob password=[REDACTED:secret] host=x"
    assert n == 1
    out, _ = redact(f"postgres://admin:{SECRET_VALUE}@db/app")
    assert out == "postgres://admin:[REDACTED:password]@db/app"


def test_counts_each_and_never_double_counts() -> None:
    text = f"token={GH}\nBearer {JWT}\n{AWS} {AWS}"
    out, n = redact(text)
    assert n == 4
    again, n2 = redact(out)
    assert (again, n2) == (out, 0)


@pytest.mark.parametrize(
    "text",
    [
        "plain log line: worker 3 finished in 120ms",
        "the bearer token authentication failed",
        "password reset requested for user 42",
        "see https://example.com/path for details",
        "ghp_short",
        "",
    ],
)
def test_no_false_positives_on_benign_text(text: str) -> None:
    assert redact(text) == (text, 0)


def test_rule_names_listed() -> None:
    assert {"private_key", "aws_access_key", "github_token", "jwt", "assignment"} <= set(REDACTION_RULES)


@settings(max_examples=100, deadline=None)
@given(prefix=st.text(max_size=50), suffix=st.text(max_size=50))
def test_property_embedded_token_always_redacted(prefix: str, suffix: str) -> None:
    out, n = redact(f"{prefix} {GH} {suffix}")
    assert GH not in out
    assert n >= 1
