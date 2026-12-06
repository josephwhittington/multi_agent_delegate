"""P1-2: AgyProvider at max_concurrency=2, and the dispatch gate re-checked after the local lock so a
job queued behind a rate limit or credit prompt never starts the CLI. Drafted by AGY, hardened by Claude."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from multi_agent_delegate.contracts import CancellationToken, DelegateError, ErrorCode, QuotaObservation
from multi_agent_delegate.providers import AgyProvider
from tests.unit.providers.test_agy import MemLeaser, code_of, make, req


def admitted_event(p: AgyProvider) -> asyncio.Event:
    """Set each time admission_check passes, so a test knows a job is past admission (and therefore
    waiting on, or holding, the local lock) without sleeping for a guessed duration."""
    event = asyncio.Event()
    original = p.admission_check

    async def wrapped() -> QuotaObservation:
        obs = await original()
        event.set()
        return obs

    p.admission_check = wrapped  # type: ignore[method-assign]
    return event


async def test_cap_two_runs_two_and_refuses_third(tmp_path: Path) -> None:
    leaser = MemLeaser()
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "c").mkdir()
    pa, _ = make(tmp_path / "a", "hang", leaser=leaser, max_concurrency=2)
    pb, _ = make(tmp_path / "b", "hang", leaser=leaser, max_concurrency=2)
    ta, tb = CancellationToken(), CancellationToken()
    task_a = asyncio.create_task(pa.generate(req(), ta))
    task_b = asyncio.create_task(pb.generate(req(), tb))
    for _ in range(200):
        if len(leaser.leases) == 2:
            break
        await asyncio.sleep(0.02)
    assert len(leaser.leases) == 2
    pc, _ = make(tmp_path / "c", leaser=leaser, max_concurrency=2)
    assert await code_of(pc) is ErrorCode.OVERLOADED
    ta.cancel("stop")
    tb.cancel("stop")
    for task in (task_a, task_b):
        with pytest.raises(DelegateError) as ei:
            await task
        assert ei.value.code is ErrorCode.CANCELLED
    assert leaser.leases == {}
    assert len(leaser.released) == 2


async def test_queued_job_refused_after_rate_limit_without_starting(tmp_path: Path) -> None:
    p, rec = make(tmp_path, "slow_rate", max_concurrency=1)
    admitted = admitted_event(p)
    job_a = asyncio.create_task(p.generate(req(), CancellationToken()))
    await asyncio.wait_for(admitted.wait(), 30)
    admitted.clear()
    job_b = asyncio.create_task(p.generate(req(), CancellationToken()))
    await asyncio.wait_for(admitted.wait(), 30)  # B passed admission while A still runs (A sleeps 1 s)
    assert not job_a.done()
    with pytest.raises(DelegateError) as ei_a:
        await job_a
    assert ei_a.value.code is ErrorCode.RATE_LIMITED
    rec.unlink()
    with pytest.raises(DelegateError) as ei_b:
        await job_b
    assert ei_b.value.code is ErrorCode.RATE_LIMITED
    assert not rec.exists()


async def test_queued_job_refused_after_credit_prompt(tmp_path: Path) -> None:
    p, rec = make(tmp_path, "success", max_concurrency=1)
    admitted = admitted_event(p)
    async with p._local_lock:
        job_b = asyncio.create_task(p.generate(req(), CancellationToken()))
        await asyncio.wait_for(admitted.wait(), 30)  # B is now past admission, waiting on the lock
        p._billing_blocked = True
    with pytest.raises(DelegateError) as ei:
        await job_b
    assert ei.value.code is ErrorCode.BILLING_POLICY_UNVERIFIED
    assert not rec.exists()
