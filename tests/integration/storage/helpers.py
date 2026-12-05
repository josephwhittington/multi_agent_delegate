"""Builders shared by the W5 integration tests."""

from __future__ import annotations

from typing import Any

from multi_agent_delegate.contracts import (
    CacheKey,
    ErrorCode,
    ErrorInfo,
    JobRecord,
    MetricSample,
    Status,
    TaskResult,
    TaskType,
    TextOutput,
    Timing,
)


def make_key(**over: Any) -> CacheKey:
    base: dict[str, Any] = {
        "provider_id": "ollama",
        "model_id": "qwen3:4b",
        "model_digest": "sha256:0123abcd",
        "template_version": "summarize-v1",
        "params_hash": "a" * 64,
        "context_hash": "b" * 64,
        "schema_hash": "c" * 64,
        "validation_version": "1",
    }
    base.update(over)
    return CacheKey(**base)


def make_result(status: Status = Status.SUCCEEDED, text: str = "result text", task_id: str = "t1") -> TaskResult:
    if status is Status.SUCCEEDED:
        return TaskResult(
            task_id=task_id,
            status=status,
            model_id="qwen3:4b",
            model_digest="sha256:0123abcd",
            output=TextOutput(text=text),
            timing=Timing(queue_ms=1, total_ms=10),
        )
    return TaskResult(
        task_id=task_id,
        status=status,
        output=TextOutput(text=text),
        timing=Timing(queue_ms=1, total_ms=10),
        error=ErrorInfo(code=ErrorCode.PROVIDER_ERROR, retryable=False, safe_message="boom"),
    )


def make_job(job_id: str, status: Status = Status.RUNNING, t: float = 1.0, **over: Any) -> JobRecord:
    base: dict[str, Any] = {
        "job_id": job_id,
        "task_id": f"task-{job_id}",
        "task_type": TaskType.SUMMARIZE,
        "status": status,
        "provider_id": "ollama",
        "model_id": "qwen3:4b",
        "created_at": t,
        "updated_at": t,
    }
    base.update(over)
    return JobRecord(**base)


def make_sample(job_id: str, t: float, **over: Any) -> MetricSample:
    base: dict[str, Any] = {
        "job_id": job_id,
        "task_type": TaskType.SUMMARIZE,
        "status": Status.SUCCEEDED,
        "provider_id": "ollama",
        "model_id": "qwen3:4b",
        "recorded_at": t,
    }
    base.update(over)
    return MetricSample(**base)
