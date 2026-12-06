"""AGY adapter against the offline fake CLI and the real 1.5.25 fixtures (T01-T04, T09, T11, T18-T22)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

from multi_agent_delegate.contracts import (
    AgySpec,
    AppConfig,
    CancellationToken,
    ChatMessage,
    DelegateError,
    ErrorCode,
    InferenceRequest,
    ProviderSpec,
    TokenCountSource,
)
from multi_agent_delegate.contracts.models import QuotaObservation
from multi_agent_delegate.providers import AgyProvider
from multi_agent_delegate.providers.agy import (
    classify_failure,
    parse_stream,
    parse_usage_json,
    pinned_settings,
    usage_from_result,
)
from multi_agent_delegate.providers.factory import build_providers
from tests.security.validation.conftest import pid_alive

FAKE = Path(__file__).resolve().parents[2] / "fixtures" / "agent_cli" / "agy" / "fake_agy.py"
FIX = FAKE.parent / "1.5.25"
SECRET = "TOP-SECRET-CONTENT-7f3a"


def fixture(name: str) -> dict[str, object]:
    return json.loads((FIX / f"{name}.json").read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def spec(**agy: object) -> ProviderSpec:
    cfg: dict[str, object] = {
        "executable": r"C:\fake\agy.exe",
        "allowed_models": ("gemini-4-hydrogen-low", "gemini-4-neon-high", "gemini-4-carbon-low"),
        "overage_policy_attested": "never",
        "quota_snapshot_ttl_s": 0,
        "max_task_seconds": 30,
    }
    cfg.update(agy)
    return ProviderSpec(id="agy", kind="agy", remote=True, agy=AgySpec.model_validate(cfg))


class MemLeaser:
    def __init__(self) -> None:
        self.leases: dict[str, str] = {}
        self.quota: QuotaObservation | None = None
        self.n = 0
        self.released: list[str] = []

    async def acquire_slot(self, pool: str, capacity: int, ttl_s: float) -> str | None:
        if sum(1 for p in self.leases.values() if p == pool) >= capacity:
            return None
        self.n += 1
        lid = f"L{self.n}"
        self.leases[lid] = pool
        return lid

    async def release_slot(self, lease_id: str) -> None:
        if self.leases.pop(lease_id, None) is not None:
            self.released.append(lease_id)

    async def get_quota_state(self, provider_id: str) -> QuotaObservation | None:
        return self.quota

    async def put_quota_state(self, observation: QuotaObservation) -> None:
        self.quota = observation


def make(
    tmp_path: Path,
    scenario: str = "success",
    *,
    response: str | None = None,
    leaser: MemLeaser | None = None,
    environ: dict[str, str] | None = None,
    **agy: object,
) -> tuple[AgyProvider, Path]:
    record = tmp_path / f"record-{scenario.replace(':', '_')}.json"
    prefix = [sys.executable, str(FAKE), "--scenario", scenario, "--record", str(record)]
    if response is not None:
        rf = tmp_path / "response.txt"
        rf.write_text(response, encoding="utf-8")
        prefix += ["--response", str(rf)]
    env = dict(environ) if environ is not None else None
    p = AgyProvider(spec(**agy), leaser=leaser, environ=env, _argv_prefix=prefix)
    return p, record


def req(model: str = "gemini-4-hydrogen-low", schema: dict[str, object] | None = None) -> InferenceRequest:
    return InferenceRequest(
        model_id=model,
        messages=(
            ChatMessage(role="system", content="Summarise."),
            ChatMessage(role="user", content=f"File a.py:\n{SECRET}"),
        ),
        context_tokens=4096,
        max_output_tokens=512,
        json_schema=schema,
        correlation_id="c1",
    )


async def gen(p: AgyProvider, r: InferenceRequest | None = None) -> object:
    return await p.generate(r or req(), CancellationToken())


async def code_of(p: AgyProvider, r: InferenceRequest | None = None) -> ErrorCode:
    with pytest.raises(DelegateError) as ei:
        await gen(p, r)
    return ei.value.code


# ---------------------------------------------------------------- pure parsing (fixtures)


def test_T21_usage_subsets_not_double_counted() -> None:
    out = parse_stream(str(fixture("stream_denied_tools")["stdout"]))
    u = usage_from_result(out.result, trusted=True)
    assert (u.input_tokens, u.output_tokens, u.total_tokens) == (13409, 693, 14102)
    assert u.cached_tokens == 8246
    assert u.thinking_tokens == 377
    assert u.input_tokens + u.output_tokens == u.total_tokens  # subsets were not added again
    assert u.token_count_source is TokenCountSource.PROVIDER


def test_T21_failed_run_usage_is_unknown_not_zero() -> None:
    out = parse_stream(str(fixture("json_print_timeout")["stdout"]))
    u = usage_from_result(out.result, trusted=False)
    assert u.input_tokens is None
    assert u.token_count_source is TokenCountSource.UNAVAILABLE


def test_T21_missing_usage_fields_stay_null() -> None:
    u = usage_from_result({"usage": {"output_tokens": 5}}, trusted=True)
    assert u.input_tokens is None
    assert u.output_tokens == 5
    assert u.total_tokens is None


def test_T18_stream_parse_counts_tool_errors_and_unknown_events() -> None:
    out = parse_stream(str(fixture("stream_denied_strict")["stdout"]) + '{"event":"future_kind"}\nnot-json\n')
    assert out.permission_mode == "strict"
    assert out.tool_errors == 3
    assert out.unknown_events == 1
    assert out.malformed_lines == 1
    assert out.status == "SUCCESS"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("json_print_timeout", ErrorCode.TIMEOUT),
        ("json_bad_model", ErrorCode.MODEL_UNAVAILABLE),
        ("stream_safety_filter", ErrorCode.BAD_OUTPUT),
    ],
)
def test_T03_real_failure_envelopes_classified(name: str, expected: ErrorCode) -> None:
    f = fixture(name)
    err = classify_failure("agy", parse_stream(str(f["stdout"])), str(f["stderr"]), int(f["exit_code"]))  # type: ignore[call-overload]
    assert err.code is expected
    assert "\\" not in err.safe_message
    assert "Users" not in err.safe_message


def test_T22_usage_json_reads_gemini_buckets_only() -> None:
    obs = parse_usage_json("agy", str(fixture("usage_full")["stdout"]), now=100.0)
    assert obs.state == "available"
    assert {b.id for b in obs.buckets} == {"gemini-weekly", "gemini-5h"}
    five, week = sorted(obs.buckets, key=lambda b: b.id != "gemini-5h")
    assert five.remaining_fraction == 1
    assert week.reset_at is not None
    assert five.reset_at is not None
    assert week.reset_at > five.reset_at  # independent windows, independent resets


def test_T22_unparseable_usage_is_unknown() -> None:
    assert parse_usage_json("agy", "nope", now=1.0).state == "unknown"


def test_T20_pinned_settings_deny_everything_and_no_credits() -> None:
    s = pinned_settings()
    assert s["useG1Credits"] is False
    assert s["agentMode"] == ""
    assert s["toolPermission"] == "strict"
    deny = set(s["permissions"]["deny"])
    assert {"command(*)", "write_file(*)", "read_file(*)", "mcp(*)", "read_url(*)"} <= deny
    assert s["permissions"]["allow"] == []


# ---------------------------------------------------------------- end to end through the fake CLI


async def test_T02_success_normalised_and_prompt_only_on_stdin(tmp_path: Path) -> None:
    p, rec = make(tmp_path, response="The summary.", environ={"SYSTEMROOT": r"C:\Windows", "LEAK_ME": SECRET})
    resp = await gen(p)
    assert resp.text == "The summary."  # type: ignore[attr-defined]
    assert resp.usage.total_tokens == 1280  # type: ignore[attr-defined]
    r = json.loads(rec.read_text(encoding="utf-8"))
    assert SECRET in r["stdin"]
    assert all(SECRET not in a for a in r["argv"])  # never in process arguments
    assert "LEAK_ME" not in r["env_keys"]  # minimal environment only
    assert r["cwd_entries"] == []  # clean empty working directory
    assert r["settings"] == pinned_settings()
    argv = r["argv"]
    assert argv[-1] == "-p="
    assert "--mode" not in argv
    assert "--dangerously-skip-permissions" not in argv
    assert "--remote-agent" not in argv
    assert "--continue" not in argv
    assert "--model" in argv
    assert argv[argv.index("--model") + 1] == "gemini-4-hydrogen-low"


async def test_structured_output_used_when_schema_given(tmp_path: Path) -> None:
    p, rec = make(tmp_path, "structured")
    schema = {"type": "object", "properties": {"summary": {"type": "string"}}}
    resp = await gen(p, req(schema=schema))
    assert json.loads(resp.text) == {"summary": "S", "key_points": ["a"]}  # type: ignore[attr-defined]
    assert json.loads(rec.read_text(encoding="utf-8"))["schema"] == schema


@pytest.mark.parametrize(
    ("scenario", "expected"),
    [
        ("auth", ErrorCode.AUTH_REQUIRED),
        ("quota", ErrorCode.QUOTA_EXHAUSTED),
        ("rate", ErrorCode.RATE_LIMITED),
        ("credits", ErrorCode.BILLING_POLICY_UNVERIFIED),
        ("cancelled", ErrorCode.CANCELLED),
        ("waiting", ErrorCode.BAD_OUTPUT),
        ("multi_result", ErrorCode.BAD_OUTPUT),
        ("no_result", ErrorCode.BAD_OUTPUT),
        ("denied_empty", ErrorCode.APPROVAL_REQUIRED),
        ("exit0_error_status", ErrorCode.PROVIDER_ERROR),
        ("nonzero_success", ErrorCode.PROVIDER_ERROR),
        ("fixture:stream_soft_denied_unpinned", ErrorCode.UNSAFE_CONFIGURATION),
        ("fixture:json_print_timeout", ErrorCode.TIMEOUT),
        ("fixture:stream_safety_filter", ErrorCode.BAD_OUTPUT),
    ],
)
async def test_T03_T19_failures_never_succeed(tmp_path: Path, scenario: str, expected: ErrorCode) -> None:
    p, _ = make(tmp_path, scenario)
    assert await code_of(p) is expected


async def test_T18_unknown_events_tolerated(tmp_path: Path) -> None:
    p, _ = make(tmp_path, "unknown_events")
    assert (await gen(p)).text == "OK"  # type: ignore[attr-defined]


async def test_T19_strict_success_with_denials_still_returns_answer(tmp_path: Path) -> None:
    p, _ = make(tmp_path, "fixture:stream_denied_strict")
    resp = await gen(p)
    assert "blocked" in resp.text  # type: ignore[attr-defined]


async def test_T01_missing_executable(tmp_path: Path) -> None:
    p = AgyProvider(spec(), _argv_prefix=[str(tmp_path / "nope" / "agy.exe")])
    assert await code_of(p) is ErrorCode.CLI_NOT_INSTALLED
    assert not (await p.health()).healthy


async def test_T01_unsupported_version(tmp_path: Path) -> None:
    p, rec = make(tmp_path, "old_version")
    assert await code_of(p) is ErrorCode.UNSUPPORTED_VERSION
    assert not rec.exists()


async def test_T01_paths_with_spaces_and_unicode(tmp_path: Path) -> None:
    odd = tmp_path / "dir with spaces" / "ünïcödé"
    odd.mkdir(parents=True)
    p, _ = make(odd, response="ok")
    assert (await gen(p)).text == "ok"  # type: ignore[attr-defined]


async def test_T04_unattested_overage_blocks_before_any_run(tmp_path: Path) -> None:
    p, rec = make(tmp_path, overage_policy_attested="unverified")
    assert await code_of(p) is ErrorCode.BILLING_POLICY_UNVERIFIED
    assert not rec.exists()


async def test_T04_auth_missing_from_usage_blocks(tmp_path: Path) -> None:
    p, rec = make(tmp_path, "usage_auth")
    assert await code_of(p) is ErrorCode.AUTH_REQUIRED
    assert not rec.exists()


async def test_non_gemini_model_refused(tmp_path: Path) -> None:
    p, rec = make(tmp_path)
    assert await code_of(p, req(model="claude-opus-5-5-high")) is ErrorCode.MODEL_UNAVAILABLE
    assert not rec.exists()


async def test_list_models_intersects_config_and_cli(tmp_path: Path) -> None:
    p, _ = make(tmp_path)
    models = await p.list_models()
    assert [m.model_id for m in models] == ["gemini-4-hydrogen-low", "gemini-4-neon-high"]
    assert all(m.remote and m.estimated_weights_bytes == 0 for m in models)
    assert [m.rank for m in models] == [0, 1]


async def test_health_reports_quota_and_billing(tmp_path: Path) -> None:
    p, _ = make(tmp_path)
    h = await p.health()
    assert h.healthy
    assert h.version == "1.5.25"
    assert "gemini-5h 100%" in h.detail
    assert "attested never" in h.detail


# ---------------------------------------------------------------- quota and admission (T09, T11, T22)


async def test_T22_exhausted_bucket_blocks_without_running(tmp_path: Path) -> None:
    p, rec = make(tmp_path, "quota_zero")
    assert await code_of(p) is ErrorCode.QUOTA_EXHAUSTED
    assert not rec.exists()
    assert p.quota_snapshot() is not None
    assert p.quota_snapshot().state == "exhausted"  # type: ignore[union-attr]


async def test_T09_T11_runtime_quota_error_cools_down_no_retry_storm(tmp_path: Path) -> None:
    p, rec = make(tmp_path, "quota")
    assert await code_of(p) is ErrorCode.QUOTA_EXHAUSTED
    rec.unlink()
    # Second attempt is refused at admission: no process starts, no fallback.
    assert await code_of(p) is ErrorCode.QUOTA_EXHAUSTED
    assert not rec.exists()


async def test_T09_rate_limit_cooldown(tmp_path: Path) -> None:
    p, rec = make(tmp_path, "rate")
    assert await code_of(p) is ErrorCode.RATE_LIMITED
    rec.unlink()
    assert await code_of(p) is ErrorCode.RATE_LIMITED
    assert not rec.exists()


async def test_T11_credit_prompt_stops_dispatch_for_good(tmp_path: Path) -> None:
    p, rec = make(tmp_path, "credits")
    assert await code_of(p) is ErrorCode.BILLING_POLICY_UNVERIFIED
    rec.unlink()
    assert await code_of(p) is ErrorCode.BILLING_POLICY_UNVERIFIED
    assert not rec.exists()


async def test_T09_unknown_quota_local_guard(tmp_path: Path) -> None:
    p, rec = make(tmp_path, "usage_garbage", unknown_quota_job_cap=2)
    for _ in range(2):
        with pytest.raises(DelegateError):  # the run itself fails (unknown scenario) but was admitted
            await gen(p)
    rec.unlink()
    assert await code_of(p) is ErrorCode.QUOTA_EXHAUSTED
    assert not rec.exists()


async def test_T10_leaser_caps_concurrency_and_releases_once(tmp_path: Path) -> None:
    leaser = MemLeaser()
    slow, _ = make(tmp_path, "hang", leaser=leaser, max_task_seconds=30)
    token = CancellationToken()
    task = asyncio.create_task(slow.generate(req(), token))
    for _ in range(200):
        if leaser.leases:
            break
        await asyncio.sleep(0.02)
    other, _ = make(tmp_path, leaser=leaser)
    assert await code_of(other) is ErrorCode.OVERLOADED
    token.cancel("stop")
    with pytest.raises(DelegateError) as ei:
        await task
    assert ei.value.code is ErrorCode.CANCELLED
    assert leaser.leases == {}
    assert leaser.released == ["L1"]
    assert leaser.quota is not None  # quota state persisted through the leaser


async def test_T07_cancel_kills_cli_process(tmp_path: Path) -> None:
    p, rec = make(tmp_path, "hang")
    token = CancellationToken()
    task = asyncio.create_task(p.generate(req(), token))
    for _ in range(300):
        if rec.exists():
            break
        await asyncio.sleep(0.02)
    pid = json.loads(rec.read_text(encoding="utf-8"))["pid"]
    token.cancel("user")
    with pytest.raises(DelegateError) as ei:
        await task
    assert ei.value.code is ErrorCode.CANCELLED
    for _ in range(100):
        if not pid_alive(pid):
            break
        await asyncio.sleep(0.1)
    assert not pid_alive(pid)


async def test_T08_output_flood_rejected(tmp_path: Path) -> None:
    p, _ = make(tmp_path, "flood", max_output_bytes=128 * 1024)
    assert await code_of(p) is ErrorCode.BAD_OUTPUT


def test_factory_builds_agy_only_when_enabled() -> None:
    on = AppConfig(providers=(spec(),))
    assert [type(x).__name__ for x in build_providers(on)] == ["AgyProvider"]
    off = AppConfig(providers=(spec().model_copy(update={"enabled": False}),))
    assert build_providers(off) == []
