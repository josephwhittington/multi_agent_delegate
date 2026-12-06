"""Single-task pipeline: happy paths, repair/promotion/escalation (T06), cache (T09), remote (T10)."""

from __future__ import annotations

from typing import Any

import pytest

from multi_agent_delegate.contracts import (
    AppConfig,
    DelegateError,
    DelegateService,
    ErrorCode,
    LimitsSpec,
    ProviderSpec,
    StorageSpec,
    ValidationProfileSpec,
    WorkspaceSpec,
)
from multi_agent_delegate.contracts.fakes import FakeClock, FakeProvider, FakeReply, FakeStore
from multi_agent_delegate.contracts.models import (
    EXPECTED_OUTPUT_KIND,
    CacheKey,
    ModelCapabilities,
    ModelProfile,
    Status,
    TaskResult,
    TaskType,
    TextOutput,
    Timing,
    ValidationCheck,
    ValidationReport,
)
from multi_agent_delegate.service import prompts

from .conftest import Factory, MutableRegistry, make_request, smart_reply, valid_text

WS = (WorkspaceSpec(id="ws", root="C:/work/ws"),)


def test_service_satisfies_protocol(make_service: Factory) -> None:
    assert isinstance(make_service().service, DelegateService)


def test_duplicate_provider_ids_rejected(make_service: Factory) -> None:
    clock = FakeClock()
    with pytest.raises(ValueError, match="duplicate provider"):
        make_service(clock=clock, providers=[FakeProvider(clock), FakeProvider(clock)])


# ------------------------------------------------------------------ happy path per task type


@pytest.mark.parametrize("task_type", list(TaskType))
async def test_happy_path_every_task_type(make_service: Factory, task_type: TaskType) -> None:
    h = make_service()
    result = await h.service.execute(make_request(task_type))
    assert result.status is Status.SUCCEEDED
    assert result.output is not None
    assert result.output.kind == EXPECTED_OUTPUT_KIND[task_type]
    assert result.attempts == 1
    assert result.job_id == "job-1"
    assert (result.provider_id, result.model_id) == ("fake", "fake-small")
    assert result.model_digest == "sha256:" + "a" * 64
    assert [e.path for e in result.evidence] == ["src/app.py"]
    assert result.validation
    assert result.validation[0].passed
    assert not result.cache_hit
    call = h.provider.calls[0]
    assert call.json_schema == {"type": "object", "properties": {"kind": {"const": EXPECTED_OUTPUT_KIND[task_type]}}}
    assert call.temperature == 0.0
    assert call.max_output_tokens == 1024
    assert call.context_tokens == 4096
    assert h.store.jobs["job-1"].status is Status.SUCCEEDED
    assert h.store.jobs["job-1"].attempts == 1
    [sample] = h.store.samples
    assert sample.status is Status.SUCCEEDED
    assert sample.task_type is task_type
    assert sample.tokens_per_s == pytest.approx(5 / 0.002)
    assert sample.retries == 0
    assert result.usage.input_tokens == 10
    assert result.usage.output_tokens == 5


async def test_structured_output_schema_only_when_supported(make_service: Factory) -> None:
    clock = FakeClock()
    prof = ModelProfile(provider_id="fake", model_id="plain", digest="sha256:" + "c" * 64)
    p = FakeProvider(clock, models=[prof], default=smart_reply)
    h = make_service(clock=clock, providers=[p])
    result = await h.service.execute(make_request())
    assert result.status is Status.SUCCEEDED
    assert p.calls[0].json_schema is None


async def test_state_transitions_recorded_in_order(make_service: Factory) -> None:
    h = make_service()
    seen: list[Status] = []
    orig = h.store.record_job

    async def spy(rec: Any) -> None:
        seen.append(rec.status)
        await orig(rec)

    h.store.record_job = spy  # type: ignore[method-assign]
    await h.service.execute(make_request())
    assert seen == [Status.QUEUED, Status.PREPARING, Status.RUNNING, Status.VALIDATING, Status.SUCCEEDED]


async def test_omitted_files_are_reported(make_service: Factory) -> None:
    h = make_service()
    result = await h.service.execute(make_request(relative_paths=("src/app.py", "missing.py")))
    assert result.status is Status.SUCCEEDED
    assert any("files not examined: missing.py (missing)" in w for w in result.warnings)
    assert "missing.py (missing)" in h.provider.calls[0].messages[1].content


async def test_large_output_warns_but_is_not_truncated(make_service: Factory) -> None:
    clock = FakeClock()
    big = TextOutput(text="x" * 3000)
    p = FakeProvider(clock, default=FakeReply(text=big.model_dump_json()))
    cfg = AppConfig(workspaces=WS, limits=LimitsSpec(max_return_tokens=100))
    h = make_service(clock=clock, providers=[p], config=cfg)
    result = await h.service.execute(make_request(TaskType.CUSTOM))
    assert result.status is Status.SUCCEEDED
    assert result.output == big
    assert any("max_return_tokens" in w for w in result.warnings)


# ------------------------------------------------------------------ authorisation / input errors


async def test_unknown_workspace_denied_before_inference(make_service: Factory) -> None:
    h = make_service()
    result = await h.service.execute(make_request(workspace_id="other"))
    assert result.status is Status.FAILED
    assert result.error is not None
    assert result.error.code is ErrorCode.ACCESS_DENIED
    assert h.provider.calls == []
    assert h.store.jobs["job-1"].error_code == "ACCESS_DENIED"


async def test_context_denied_path_is_access_denied(make_service: Factory) -> None:
    h = make_service()
    h.context.denied.add("src/app.py")
    result = await h.service.execute(make_request())
    assert result.error is not None
    assert result.error.code is ErrorCode.ACCESS_DENIED
    assert h.provider.calls == []


@pytest.mark.parametrize(
    ("profile", "trusted", "code"),
    [("nope", True, ErrorCode.INVALID_INPUT), ("pytest", False, ErrorCode.ACCESS_DENIED), ("pytest", True, None)],
)
async def test_validation_profile_authorisation(
    make_service: Factory, profile: str, trusted: bool, code: ErrorCode | None
) -> None:
    cfg = AppConfig(
        workspaces=(WorkspaceSpec(id="ws", root="C:/w", trusted=trusted),),
        validation_profiles=(ValidationProfileSpec(name="pytest", argv=("pytest",)),),
    )
    h = make_service(config=cfg)
    result = await h.service.execute(make_request(validation_profile=profile))
    if code is None:
        assert result.status is Status.SUCCEEDED
    else:
        assert result.error is not None
        assert result.error.code is code


async def test_patch_proposal_allowed_without_allow_patch(make_service: Factory) -> None:
    h = make_service()
    result = await h.service.execute(make_request(TaskType.PROPOSE_PATCH, allow_patch=False))
    assert result.status is Status.SUCCEEDED


async def test_context_overflow_never_calls_provider(make_service: Factory) -> None:
    h = make_service()
    result = await h.service.execute(make_request(context_tokens=256, max_output_tokens=200))
    assert result.status is Status.FAILED
    assert result.error is not None
    assert result.error.code is ErrorCode.CONTEXT_OVERFLOW
    assert h.provider.calls == []


async def test_execute_rejects_dependencies_outside_batch(make_service: Factory) -> None:
    h = make_service()
    with pytest.raises(DelegateError) as ei:
        await h.service.execute(make_request(dependency_ids=("x",)))
    assert ei.value.code is ErrorCode.INVALID_INPUT


async def test_non_retryable_provider_error_fails_once(make_service: Factory) -> None:
    h = make_service()
    h.provider.script("fake-small", FakeReply(error=DelegateError(ErrorCode.CONTEXT_OVERFLOW, "too long")))
    result = await h.service.execute(make_request())
    assert result.status is Status.FAILED
    assert result.error is not None
    assert result.error.code is ErrorCode.CONTEXT_OVERFLOW
    assert result.attempts == 1
    assert len(h.provider.calls) == 1


async def test_internal_bug_maps_to_provider_error(make_service: Factory) -> None:
    class Boom:
        def parse(self, request: Any, text: str) -> Any:
            raise RuntimeError("bug")

        def output_json_schema(self, request: Any) -> dict[str, Any]:
            return {}

        def repair_prompt(self, request: Any, text: str, error: str) -> str:
            return "again"

    h = make_service(parser=Boom())
    result = await h.service.execute(make_request())
    assert result.status is Status.FAILED
    assert result.error is not None
    assert result.error.code is ErrorCode.PROVIDER_ERROR
    assert result.error.safe_message == "internal error"


async def test_concurrent_reuse_of_same_request_object(make_service: Factory) -> None:
    import asyncio

    h = make_service()
    req = make_request()
    a, b = await asyncio.gather(h.service.execute(req), h.service.execute(req))
    assert a.status is b.status is Status.SUCCEEDED
    assert {a.job_id, b.job_id} == {"job-1", "job-2"}


# ------------------------------------------------------------------ T06 repair / promotion / escalation


async def test_T06_malformed_json_repaired_once(make_service: Factory) -> None:
    h = make_service()
    h.provider.script("fake-small", FakeReply(text="{not json"), FakeReply(text=valid_text("summary")))
    result = await h.service.execute(make_request())
    assert result.status is Status.SUCCEEDED
    assert result.attempts == 2
    assert result.model_id == "fake-small"
    assert h.parser.repairs == ["t1"]
    repair_call = h.provider.calls[1]
    roles = [m.role for m in repair_call.messages]
    assert roles == ["system", "user", "assistant", "user"]
    assert repair_call.messages[2].content == "{not json"
    assert "previous reply was invalid" in repair_call.messages[3].content
    assert result.usage.input_tokens == 20  # summed over both calls
    assert h.store.samples[0].retries == 1


async def test_T06_malformed_twice_promotes_to_larger_model(make_service: Factory) -> None:
    h = make_service()
    h.provider.script("fake-small", FakeReply(text="bad"), FakeReply(text="still bad"))
    h.provider.script("fake-large", FakeReply(text=valid_text("summary")))
    result = await h.service.execute(make_request())
    assert result.status is Status.SUCCEEDED
    assert result.model_id == "fake-large"
    assert result.model_digest == "sha256:" + "b" * 64
    assert result.attempts == 3
    assert [c.model_id for c in h.provider.calls] == ["fake-small", "fake-small", "fake-large"]
    assert any("promoted from fake-small to fake-large" in w for w in result.warnings)


async def test_T06_persistent_garbage_escalates_without_false_success(make_service: Factory) -> None:
    clock = FakeClock()
    p = FakeProvider(clock, default=FakeReply(text="garbage"))
    h = make_service(clock=clock, providers=[p])
    result = await h.service.execute(make_request())
    assert result.status is Status.NEEDS_ESCALATION
    assert result.output is None
    assert result.attempts == 4  # (1 + 1 repair) per model, 1 promotion
    assert len(p.calls) == 4
    assert result.escalation_reason is not None
    assert "BAD_OUTPUT" in result.escalation_reason
    assert "fake-small" in result.escalation_reason
    assert "fake-large" in result.escalation_reason
    assert result.error is not None
    assert result.error.code is ErrorCode.BAD_OUTPUT
    assert any("withheld" in w for w in result.warnings)
    assert h.store.samples[0].escalated
    assert h.store.cache == {}


async def test_T06_repairable_validation_failure_repaired(make_service: Factory) -> None:
    h = make_service()
    bad = ValidationReport(
        passed=False, checks=(ValidationCheck(name="evidence_lines", passed=False),), repairable=True
    )
    h.validator.queue("t1", bad)
    result = await h.service.execute(make_request())
    assert result.status is Status.SUCCEEDED
    assert result.attempts == 2
    assert [v.passed for v in result.validation] == [False, True]
    assert h.parser.repairs == ["t1"]
    assert [m.role for m in h.provider.calls[1].messages] == ["system", "user", "assistant", "user"]
    assert h.store.samples[0].validation_failed


async def test_T06_non_repairable_validation_failure_promotes_then_escalates(make_service: Factory) -> None:
    h = make_service()
    bad = ValidationReport(passed=False, checks=(ValidationCheck(name="patch_paths", passed=False),))
    h.validator.queue("t1", bad, bad)
    result = await h.service.execute(make_request(TaskType.PROPOSE_PATCH))
    assert result.status is Status.NEEDS_ESCALATION
    assert result.attempts == 2
    assert [c.model_id for c in h.provider.calls] == ["fake-small", "fake-large"]
    assert result.escalation_reason is not None
    assert "patch_paths" in result.escalation_reason
    assert result.error is not None
    assert result.error.code is ErrorCode.VALIDATION_FAILED
    assert len(result.validation) == 2


async def test_T06_no_promotion_when_disabled(make_service: Factory) -> None:
    clock = FakeClock()
    p = FakeProvider(clock, default=FakeReply(text="garbage"))
    cfg = AppConfig(workspaces=WS, limits=LimitsSpec(max_promotions=0, max_repairs=0))
    h = make_service(clock=clock, providers=[p], config=cfg)
    result = await h.service.execute(make_request())
    assert result.status is Status.NEEDS_ESCALATION
    assert result.attempts == 1


async def test_model_unavailable_falls_back_to_next_rank(make_service: Factory) -> None:
    clock = FakeClock()
    p = FakeProvider(clock, default=smart_reply)
    ghost = ModelProfile(provider_id="fake", model_id="ghost", digest="sha256:" + "d" * 64, rank=-1)
    h = make_service(clock=clock, providers=[p], registry=MutableRegistry([ghost, *p.models]))
    result = await h.service.execute(make_request())
    assert result.status is Status.SUCCEEDED
    assert result.model_id == "fake-small"


async def test_all_models_unavailable_fails(make_service: Factory) -> None:
    clock = FakeClock()
    p = FakeProvider(clock, default=smart_reply)
    ghost = ModelProfile(provider_id="fake", model_id="ghost", digest="sha256:" + "d" * 64)
    h = make_service(clock=clock, providers=[p], registry=MutableRegistry([ghost]))
    result = await h.service.execute(make_request())
    assert result.status is Status.FAILED
    assert result.error is not None
    assert result.error.code is ErrorCode.MODEL_UNAVAILABLE


async def test_provider_bad_wire_output_promotes(make_service: Factory) -> None:
    h = make_service()
    h.provider.script("fake-small", FakeReply(error=DelegateError(ErrorCode.BAD_OUTPUT, "truncated stream")))
    result = await h.service.execute(make_request())
    assert result.status is Status.SUCCEEDED
    assert result.model_id == "fake-large"


async def test_no_eligible_model_for_task(make_service: Factory) -> None:
    clock = FakeClock()
    prof = ModelProfile(provider_id="fake", model_id="m", allowed_tasks=frozenset({TaskType.CLASSIFY}))
    p = FakeProvider(clock, models=[prof])
    h = make_service(clock=clock, providers=[p])
    result = await h.service.execute(make_request(TaskType.SUMMARIZE))
    assert result.error is not None
    assert result.error.code is ErrorCode.MODEL_UNAVAILABLE
    assert p.calls == []


# ------------------------------------------------------------------ T09 cache


async def test_T09_identical_request_hits_cache(make_service: Factory) -> None:
    h = make_service()
    first = await h.service.execute(make_request())
    assert len(h.store.cache) == 1
    second = await h.service.execute(make_request(task_id="t2"))
    assert second.status is Status.SUCCEEDED
    assert second.cache_hit
    assert second.task_id == "t2"
    assert second.job_id == "job-2"
    assert second.attempts == 0
    assert second.output == first.output
    assert len(h.provider.calls) == 1
    assert h.store.samples[-1].cache_hit
    assert second.usage.input_tokens is None


async def test_T09_changed_file_content_misses(make_service: Factory) -> None:
    h = make_service()
    await h.service.execute(make_request())
    h.context.files["ws"]["src/app.py"] = "def add(a, b):\n    return b + a\n"
    second = await h.service.execute(make_request())
    assert not second.cache_hit
    assert len(h.provider.calls) == 2


async def test_T09_changed_model_digest_misses(make_service: Factory) -> None:
    h = make_service()
    await h.service.execute(make_request())
    new_small = h.registry.items[0].model_copy(update={"digest": "sha256:" + "e" * 64})
    h.provider.models[0] = new_small
    h.registry.items[0] = new_small
    second = await h.service.execute(make_request())
    assert not second.cache_hit
    assert len(h.provider.calls) == 2


async def test_T09_changed_template_version_misses(make_service: Factory, monkeypatch: pytest.MonkeyPatch) -> None:
    h = make_service()
    await h.service.execute(make_request())
    monkeypatch.setattr(prompts, "TEMPLATE_VERSION", "999")
    second = await h.service.execute(make_request())
    assert not second.cache_hit
    assert len(h.provider.calls) == 2


async def test_T09_changed_prompt_misses(make_service: Factory) -> None:
    h = make_service()
    await h.service.execute(make_request())
    second = await h.service.execute(make_request(prompt="Something else"))
    assert not second.cache_hit


@pytest.mark.parametrize("allow_unresolved", [False, True])
async def test_T09_unknown_digest_cache_policy(make_service: Factory, allow_unresolved: bool) -> None:
    clock = FakeClock()
    prof = ModelProfile(provider_id="fake", model_id="nodigest", capabilities=ModelCapabilities(structured_output=True))
    p = FakeProvider(clock, models=[prof], default=smart_reply)
    cfg = AppConfig(workspaces=WS, storage=StorageSpec(allow_unresolved_model_cache=allow_unresolved))
    h = make_service(clock=clock, providers=[p], config=cfg)
    await h.service.execute(make_request())
    second = await h.service.execute(make_request())
    if allow_unresolved:
        assert second.cache_hit
        assert len(p.calls) == 1
        [key_result] = h.store.cache.values()
        assert key_result.status is Status.SUCCEEDED
    else:
        assert h.store.cache == {}
        assert not second.cache_hit
        assert len(p.calls) == 2


async def test_T09_failed_output_not_cached(make_service: Factory) -> None:
    clock = FakeClock()
    p = FakeProvider(clock, default=FakeReply(text="garbage"))
    h = make_service(clock=clock, providers=[p])
    await h.service.execute(make_request())
    assert h.store.cache == {}


async def test_T09_digest_drift_during_job_not_cached(make_service: Factory) -> None:
    h = make_service()
    # Registry says digest "a…", the provider now reports a different digest for the same model.
    h.provider.models[0] = h.provider.models[0].model_copy(update={"digest": "sha256:" + "f" * 64})
    result = await h.service.execute(make_request())
    assert result.status is Status.SUCCEEDED
    assert h.store.cache == {}
    assert any("digest changed" in w for w in result.warnings)


async def test_T09_non_success_cache_entry_is_a_miss(make_service: Factory) -> None:
    class PoisonStore(FakeStore):
        async def get_cache(self, key: CacheKey) -> TaskResult | None:
            return TaskResult(
                task_id="x",
                status=Status.NEEDS_ESCALATION,
                escalation_reason="r",
                timing=Timing(queue_ms=0, total_ms=0),
            )

    h = make_service(store=PoisonStore())
    result = await h.service.execute(make_request())
    assert not result.cache_hit
    assert len(h.provider.calls) == 1


async def test_store_failures_do_not_fail_the_task(make_service: Factory) -> None:
    class BrokenStore(FakeStore):
        async def get_cache(self, key: CacheKey) -> TaskResult | None:
            raise DelegateError(ErrorCode.STORAGE_ERROR, "locked")

        async def put_cache(self, key: CacheKey, result: TaskResult) -> None:
            raise DelegateError(ErrorCode.STORAGE_ERROR, "locked")

        async def record_job(self, record: Any) -> None:
            raise DelegateError(ErrorCode.STORAGE_ERROR, "locked")

        async def record_metrics(self, sample: Any) -> None:
            raise DelegateError(ErrorCode.STORAGE_ERROR, "locked")

    h = make_service(store=BrokenStore())
    result = await h.service.execute(make_request())
    assert result.status is Status.SUCCEEDED


# ------------------------------------------------------------------ T10 remote authorisation


def _remote_setup(clock: FakeClock, *, with_local: bool) -> list[FakeProvider]:
    cloud = FakeProvider(
        clock,
        provider_id="cloud",
        remote=True,
        default=smart_reply,
        models=[
            ModelProfile(
                provider_id="cloud",
                model_id="big-remote",
                digest="sha256:" + "9" * 64,
                remote=True,
                rank=-5,
                capabilities=ModelCapabilities(structured_output=True),
            )
        ],
    )
    provs = [cloud]
    if with_local:
        provs.append(FakeProvider(clock, default=smart_reply))
    return provs


@pytest.mark.parametrize(
    ("config_allows", "request_allows", "expected_provider"),
    [(False, False, "fake"), (True, False, "fake"), (False, True, "fake"), (True, True, "cloud")],
)
async def test_T10_remote_requires_both_authorisations(
    make_service: Factory, config_allows: bool, request_allows: bool, expected_provider: str
) -> None:
    clock = FakeClock()
    provs = _remote_setup(clock, with_local=True)
    cfg = AppConfig(
        workspaces=tuple(w.model_copy(update={"allow_remote": True}) for w in WS),
        allow_remote=config_allows,
        providers=(ProviderSpec(id="cloud", kind="openai_compat", base_url="https://x", remote=True),),
    )
    h = make_service(clock=clock, providers=provs, config=cfg)
    result = await h.service.execute(make_request(allow_remote=request_allows))
    assert result.status is Status.SUCCEEDED
    assert result.provider_id == expected_provider
    if expected_provider == "fake":
        assert provs[0].calls == []


async def test_T10_remote_needs_workspace_approval(make_service: Factory) -> None:
    clock = FakeClock()
    provs = _remote_setup(clock, with_local=True)
    cfg = AppConfig(
        workspaces=WS,  # allow_remote defaults to False
        allow_remote=True,
        providers=(ProviderSpec(id="cloud", kind="openai_compat", base_url="https://x", remote=True),),
    )
    h = make_service(clock=clock, providers=provs, config=cfg)
    result = await h.service.execute(make_request(allow_remote=True))
    assert result.provider_id == "fake"
    assert provs[0].calls == []


@pytest.mark.parametrize(("config_allows", "request_allows"), [(False, False), (True, False), (False, True)])
async def test_T10_remote_only_is_access_denied(
    make_service: Factory, config_allows: bool, request_allows: bool
) -> None:
    clock = FakeClock()
    provs = _remote_setup(clock, with_local=False)
    h = make_service(clock=clock, providers=provs, config=AppConfig(workspaces=WS, allow_remote=config_allows))
    result = await h.service.execute(make_request(allow_remote=request_allows))
    assert result.status is Status.FAILED
    assert result.error is not None
    assert result.error.code is ErrorCode.ACCESS_DENIED
    assert provs[0].calls == []


async def test_T10_remote_flag_from_config_spec_alone(make_service: Factory) -> None:
    """A provider marked remote only in config (adapter and profile say local) is still remote."""
    clock = FakeClock()
    p = FakeProvider(clock, default=smart_reply)
    cfg = AppConfig(workspaces=WS, providers=(ProviderSpec(id="fake", kind="openai_compat", remote=True),))
    h = make_service(clock=clock, providers=[p], config=cfg)
    result = await h.service.execute(make_request())
    assert result.error is not None
    assert result.error.code is ErrorCode.ACCESS_DENIED
    assert p.calls == []
