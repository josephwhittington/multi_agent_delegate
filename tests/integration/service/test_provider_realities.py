"""Integrator findings from W1: thinking-model output headroom, finish_reason=length, the provider's
own context pre-check and digest discovery."""

from __future__ import annotations

from typing import Any

from multi_agent_delegate.contracts import DelegateError, ErrorCode
from multi_agent_delegate.contracts.fakes import FakeClock, FakeOutputParser, FakeProvider, FakeReply
from multi_agent_delegate.contracts.models import (
    InferenceRequest,
    InferenceResponse,
    ModelCapabilities,
    ModelProfile,
    Status,
    TaskType,
)
from multi_agent_delegate.service.app import MIN_OUTPUT_TOKENS

from .conftest import Factory, make_request, smart_reply


async def test_output_tokens_floor_for_thinking_models(make_service: Factory) -> None:
    h = make_service()
    result = await h.service.execute(make_request(max_output_tokens=32))
    assert result.status is Status.SUCCEEDED
    assert h.provider.calls[0].max_output_tokens == MIN_OUTPUT_TOKENS


async def test_output_floor_respects_model_output_cap(make_service: Factory) -> None:
    clock = FakeClock()
    prof = ModelProfile(
        provider_id="fake",
        model_id="tiny",
        digest="sha256:" + "c" * 64,
        capabilities=ModelCapabilities(structured_output=True, max_output_tokens=256),
    )
    p = FakeProvider(clock, models=[prof], default=smart_reply)
    h = make_service(clock=clock, providers=[p])
    await h.service.execute(make_request(max_output_tokens=32))
    assert p.calls[0].max_output_tokens == 256


class LengthProvider(FakeProvider):
    """First reply hits the token limit (finish_reason=length), then a valid reply."""

    def __init__(self, clock: FakeClock, first_text: str) -> None:
        super().__init__(clock, default=smart_reply)
        self.first_text = first_text

    async def generate(self, request: InferenceRequest, cancellation: Any) -> InferenceResponse:
        resp = await super().generate(request, cancellation)
        if len(self.calls) == 1:
            return resp.model_copy(update={"text": self.first_text, "finish_reason": "length"})
        return resp


async def test_length_with_empty_text_is_bad_output_and_repaired(make_service: Factory) -> None:
    clock = FakeClock()
    p = LengthProvider(clock, "")
    h = make_service(clock=clock, providers=[p])
    result = await h.service.execute(make_request())
    assert result.status is Status.SUCCEEDED
    assert result.attempts == 2
    assert h.parser.repairs == ["t1"]


async def test_length_with_unparseable_text_repaired_even_if_parser_says_not_retryable(
    make_service: Factory,
) -> None:
    class StrictParser(FakeOutputParser):
        def parse(self, request: Any, text: str) -> Any:
            if not text.startswith("{"):
                raise DelegateError(ErrorCode.BAD_OUTPUT, "not json", retryable=False)
            return super().parse(request, text)

    clock = FakeClock()
    p = LengthProvider(clock, "<think>long reasoning that never fin")
    h = make_service(clock=clock, providers=[p], parser=StrictParser())
    result = await h.service.execute(make_request())
    assert result.status is Status.SUCCEEDED
    assert result.attempts == 2


async def test_length_garbage_forever_escalates_with_reason(make_service: Factory) -> None:
    clock = FakeClock()

    class AlwaysLength(FakeProvider):
        async def generate(self, request: InferenceRequest, cancellation: Any) -> InferenceResponse:
            resp = await super().generate(request, cancellation)
            return resp.model_copy(update={"text": "", "finish_reason": "length"})

    h = make_service(clock=clock, providers=[AlwaysLength(clock)])
    result = await h.service.execute(make_request())
    assert result.status is Status.NEEDS_ESCALATION
    assert result.escalation_reason is not None
    assert "finish_reason=length" in result.escalation_reason


async def test_request_that_provider_would_reject_fails_before_call(make_service: Factory) -> None:
    class HugeRepair(FakeOutputParser):
        def repair_prompt(self, request: Any, text: str, error: str) -> str:
            return "x" * 200_000

    h = make_service(parser=HugeRepair())
    h.provider.script("fake-small", FakeReply(text="bad"))
    result = await h.service.execute(make_request())
    assert result.status is Status.FAILED
    assert result.error is not None
    assert result.error.code is ErrorCode.CONTEXT_OVERFLOW
    assert result.attempts == 1
    assert len(h.provider.calls) == 1


async def test_discovery_runs_once_before_first_generate(make_service: Factory) -> None:
    clock = FakeClock()

    class Counting(FakeProvider):
        listed = 0

        async def list_models(self) -> Any:
            self.listed += 1
            return await super().list_models()

    class Broken(FakeProvider):
        async def list_models(self) -> Any:
            raise DelegateError(ErrorCode.PROVIDER_ERROR, "down")

    p = Counting(clock, default=smart_reply)
    h = make_service(
        clock=clock,
        providers=[p, Broken(clock, provider_id="other")],
        registry=None,
    )
    assert p.listed == 0
    await h.service.execute(make_request())
    await h.service.execute(make_request(TaskType.CLASSIFY, "t2"))
    await h.service.list_models()
    assert p.listed == 1
