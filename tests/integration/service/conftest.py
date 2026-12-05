"""W8 service harness: the real ``DelegateServiceImpl`` wired to the contract fakes."""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import pytest

from multi_agent_delegate.contracts import AppConfig, ResourceEstimator, WorkerCallback, WorkspaceSpec
from multi_agent_delegate.contracts.fakes import (
    FakeClock,
    FakeContextBuilder,
    FakeOutputParser,
    FakeProvider,
    FakeReply,
    FakeScheduler,
    FakeStore,
    FakeValidator,
)
from multi_agent_delegate.contracts.models import (
    ClassifyOutput,
    CodeOutput,
    ExplanationOutput,
    ExtractOutput,
    InferenceRequest,
    LogAnalysisOutput,
    ModelProfile,
    PatchOutput,
    ReviewOutput,
    SummaryOutput,
    TaskRequest,
    TaskType,
    TextOutput,
)
from multi_agent_delegate.service.app import DeadlineTimer, DelegateServiceImpl

FILES = {"ws": {"src/app.py": "def add(a, b):\n    return a + b\n", "README.md": "# demo\n"}}

VALID_BY_KIND: dict[str, Any] = {
    "summary": SummaryOutput(summary="adds numbers", key_points=("pure",)),
    "extract": ExtractOutput(data={"name": "add"}),
    "classify": ClassifyOutput(label="utility"),
    "explanation": ExplanationOutput(explanation="returns a+b"),
    "review": ReviewOutput(summary="fine"),
    "patch": PatchOutput(diff="--- a/src/app.py\n+++ b/src/app.py\n@@ -1 +1 @@\n-x\n+y\n"),
    "code": CodeOutput(code="print(1)"),
    "log_analysis": LogAnalysisOutput(summary="no errors"),
    "text": TextOutput(text="ok"),
}

_KIND_RE = re.compile(r'"kind" field must be "([a-z_]+)"')


def valid_text(kind: str) -> str:
    return json.dumps(VALID_BY_KIND[kind].model_dump(mode="json"))


def kind_of(request: InferenceRequest) -> str:
    m = _KIND_RE.search(request.messages[0].content)
    assert m, "system prompt must state the expected kind"
    return m.group(1)


def smart_reply(request: InferenceRequest) -> FakeReply:
    """Valid JSON of the expected kind, unless the task prompt says FAILME."""
    if "FAILME" in request.messages[1].content:
        return FakeReply(text="not json at all")
    return FakeReply(text=valid_text(kind_of(request)))


def make_request(task_type: TaskType = TaskType.SUMMARIZE, task_id: str = "t1", **kw: Any) -> TaskRequest:
    base: dict[str, Any] = {
        "task_id": task_id,
        "task_type": task_type,
        "prompt": "Summarise the module",
        "workspace_id": "ws",
        "relative_paths": ("src/app.py",),
    }
    base.update(kw)
    return TaskRequest(**base)


class MutableRegistry:
    def __init__(self, profiles: Sequence[ModelProfile]) -> None:
        self.items = list(profiles)

    def profiles(self) -> Sequence[ModelProfile]:
        return self.items


@dataclass
class Harness:
    service: DelegateServiceImpl
    provider: FakeProvider
    providers: list[FakeProvider]
    store: FakeStore
    clock: FakeClock
    context: FakeContextBuilder
    parser: FakeOutputParser
    validator: Any
    registry: MutableRegistry
    schedulers: list[FakeScheduler] = field(default_factory=list)


Factory = Callable[..., Harness]


@pytest.fixture
def make_service() -> Factory:
    def _make(
        *,
        config: AppConfig | None = None,
        clock: FakeClock | None = None,
        providers: list[FakeProvider] | None = None,
        files: dict[str, dict[str, str]] | None = None,
        validator: Any = None,
        store: FakeStore | None = None,
        registry: MutableRegistry | None = None,
        deadline_timer: DeadlineTimer | None = None,
        parser: Any = None,
        seed: int = 0,
    ) -> Harness:
        clock = clock or FakeClock()
        if providers is None:
            providers = [FakeProvider(clock, default=smart_reply)]
        cfg = config or AppConfig(workspaces=(WorkspaceSpec(id="ws", root="C:/work/ws"),))
        ctx = FakeContextBuilder({k: dict(v) for k, v in (files or FILES).items()})
        reg = registry or MutableRegistry([m for p in providers for m in p.models])
        st = store or FakeStore()
        val = validator or FakeValidator()
        par = parser or FakeOutputParser()
        schedulers: list[FakeScheduler] = []

        def factory(worker: WorkerCallback, estimator: ResourceEstimator) -> FakeScheduler:
            s = FakeScheduler(worker, clock)
            schedulers.append(s)
            return s

        svc = DelegateServiceImpl(
            config=cfg,
            providers=providers,
            context=ctx,
            parser=par,
            validator=val,
            store=st,
            scheduler_factory=factory,
            clock=clock,
            rng=random.Random(seed),
            registry=reg,
            deadline_timer=deadline_timer,
        )
        return Harness(svc, providers[0], providers, st, clock, ctx, par, val, reg, schedulers)

    return _make
