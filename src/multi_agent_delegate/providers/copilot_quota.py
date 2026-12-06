"""Application-side Copilot credit and quota admission policy.

Tracks billing attestation, exhaustion windows, rate-limit backoff and the
unknown-quota job guard independently of the provider transport so
``CopilotProvider`` can enforce admission without duplicating gate logic.
"""

from __future__ import annotations

import asyncio
import random
import re
from collections.abc import Callable
from typing import Literal

from multi_agent_delegate.contracts.config import CopilotSpec
from multi_agent_delegate.contracts.errors import DelegateError, ErrorCode
from multi_agent_delegate.contracts.models import QuotaObservation
from multi_agent_delegate.contracts.protocols import SlotLeaser
from multi_agent_delegate.contracts.runtime import Clock

__all__ = ["CopilotCreditPolicy"]

_BASE_BACKOFF_S = 30.0
_MAX_BACKOFF_S = 900.0
_JITTER_FRACTION = 0.10
_SECRET_RE = re.compile(
    r"(?:gh[pousr]_[A-Za-z0-9_]{8,}|github_pat_[A-Za-z0-9_]{8,}|Bearer\s+[A-Za-z0-9._\-]+|sk-[A-Za-z0-9]{8,})",
    re.IGNORECASE,
)

QuotaState = Literal["available", "unknown", "cooldown", "exhausted", "auth_required", "disabled"]


def _sanitize_detail(detail: str) -> str:
    """Redact credential-like tokens and bound length for safe persistence."""
    cleaned = _SECRET_RE.sub("[REDACTED]", detail)
    return cleaned[:500]


class CopilotCreditPolicy:
    """Credit/quota admission gate for GitHub Copilot CLI runs.

    ``admit()`` returns ``cfg.max_ai_credits_per_job`` (passed as
    ``--max-ai-credits``). That native CLI cap is a **soft** session limit:
    usage is only known after a model response returns, so a single run can
    still overshoot it and it does **not** prevent overage on its own.
    Credits are native Copilot AI credit units, never derived from tokens.
    """

    def __init__(
        self,
        cfg: CopilotSpec,
        provider_id: str,
        clock: Clock,
        *,
        leaser: SlotLeaser | None = None,
        rng: Callable[[], float] | None = None,
    ) -> None:
        self._cfg = cfg
        self._provider_id = provider_id
        self._clock = clock
        self._leaser = leaser
        self._rng: Callable[[], float] = rng if rng is not None else random.random
        self._lock = asyncio.Lock()
        self._state: QuotaState = "unknown"
        self._observed_at: float = clock.now()
        self._cooldown_until: float | None = None
        self._detail: str = ""
        self._rate_limit_strikes: int = 0
        self._jobs_since_known_quota: int = 0

    def billing_verified(self) -> bool:
        """Return True only when paid overage is attested as ``'never'``."""
        return self._cfg.overage_policy_attested == "never" and not self._cfg.allow_paid_overage

    def _build_snapshot(self) -> QuotaObservation:
        return QuotaObservation(
            provider_id=self._provider_id,
            state=self._state,
            observed_at=self._observed_at,
            source="application",
            cooldown_until=self._cooldown_until,
            detail=self._detail,
        )

    def snapshot(self) -> QuotaObservation:
        """Return the current application-side quota observation."""
        return self._build_snapshot()

    async def _sync_from_leaser(self) -> None:
        if self._leaser is None:
            return
        remote = await self._leaser.get_quota_state(self._provider_id)
        if remote is not None and remote.observed_at >= self._observed_at:
            self._state = remote.state
            self._observed_at = remote.observed_at
            self._cooldown_until = remote.cooldown_until
            self._detail = _sanitize_detail(remote.detail)

    async def _persist_to_leaser(self) -> None:
        if self._leaser is not None:
            await self._leaser.put_quota_state(self._build_snapshot())

    async def admit(self) -> float:
        """Check billing, exhaustion, cooldown and unknown-quota gates.

        Returns the native ``--max-ai-credits`` cap to pass to the CLI. Note
        that the native CLI cap is soft and does not prevent overage; account
        overage protection relies on ``billing_verified()``.
        """
        async with self._lock:
            if not self.billing_verified():
                raise DelegateError(
                    ErrorCode.BILLING_POLICY_UNVERIFIED,
                    f'{self._provider_id}: set overage_policy_attested = "never" after confirming '
                    "additional paid usage is disabled",
                )
            await self._sync_from_leaser()
            now = self._clock.now()
            if self._state == "exhausted":
                if self._cooldown_until is not None and now < self._cooldown_until:
                    raise DelegateError(
                        ErrorCode.QUOTA_EXHAUSTED,
                        f"{self._provider_id}: quota exhausted until reset",
                        retryable=False,
                    )
                self._state = "unknown"
                self._cooldown_until = None
                self._observed_at = now
                self._detail = ""
                await self._persist_to_leaser()
            if self._state == "cooldown":
                if self._cooldown_until is not None and now < self._cooldown_until:
                    remaining = max(0, int(self._cooldown_until - now))
                    raise DelegateError(
                        ErrorCode.RATE_LIMITED,
                        f"{self._provider_id}: rate limited; cooling down for {remaining} s",
                        retryable=False,
                    )
                self._state = "unknown"
                self._cooldown_until = None
                self._observed_at = now
                self._detail = ""
                await self._persist_to_leaser()
            if self._state == "unknown":
                if self._cfg.quota_unknown_policy == "block":
                    raise DelegateError(
                        ErrorCode.QUOTA_EXHAUSTED,
                        f"{self._provider_id}: quota unknown and policy is set to block",
                        retryable=False,
                    )
                if self._jobs_since_known_quota >= self._cfg.unknown_quota_job_cap:
                    raise DelegateError(
                        ErrorCode.QUOTA_EXHAUSTED,
                        f"{self._provider_id}: unknown-quota job cap ({self._cfg.unknown_quota_job_cap}) reached",
                        retryable=False,
                    )
                self._jobs_since_known_quota += 1
            return self._cfg.max_ai_credits_per_job

    async def record_result(self, credits: float | None, *, ok: bool) -> None:
        """Record the outcome of a Copilot run using native AI credit units."""
        async with self._lock:
            now = self._clock.now()
            self._observed_at = now
            if ok:
                self._rate_limit_strikes = 0
                self._cooldown_until = None
                if credits is not None:
                    self._state = "available"
                    self._jobs_since_known_quota = 0
                    self._detail = f"last run used {credits:.4g} AI credits"
                else:
                    self._state = "unknown"
                    self._detail = "last run succeeded; credits unavailable"
            else:
                if self._state not in ("exhausted", "cooldown"):
                    self._state = "unknown"
                self._detail = "last run failed"
            await self._persist_to_leaser()

    async def record_rate_limited(self, retry_after_s: float | None) -> None:
        """Record a rate-limit response and schedule cooldown with exponential backoff."""
        async with self._lock:
            now = self._clock.now()
            if retry_after_s is not None:
                delay = max(0.0, float(retry_after_s))
            else:
                base = min(_MAX_BACKOFF_S, _BASE_BACKOFF_S * (2 ** self._rate_limit_strikes))
                jitter = 1.0 + (2.0 * self._rng() - 1.0) * _JITTER_FRACTION
                delay = base * jitter
            self._rate_limit_strikes += 1
            until = now + delay
            self._state = "cooldown"
            self._cooldown_until = max(self._cooldown_until or 0.0, until)
            self._observed_at = now
            self._detail = f"rate limited for {delay:.1f}s"
            await self._persist_to_leaser()

    async def record_exhausted(self, reset_at: float | None, detail: str) -> None:
        """Record quota exhaustion until ``reset_at`` (or ``quota_unknown_cooldown_seconds``)."""
        async with self._lock:
            now = self._clock.now()
            until = reset_at if reset_at is not None else now + self._cfg.quota_unknown_cooldown_seconds
            self._state = "exhausted"
            self._cooldown_until = until
            self._observed_at = now
            self._detail = _sanitize_detail(detail)
            await self._persist_to_leaser()
