"""Stable error codes and the typed exception every layer raises (spec §3)."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class ErrorCode(StrEnum):
    INVALID_INPUT = "INVALID_INPUT"
    ACCESS_DENIED = "ACCESS_DENIED"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    OVERLOADED = "OVERLOADED"
    TIMEOUT = "TIMEOUT"
    CANCELLED = "CANCELLED"
    CONTEXT_OVERFLOW = "CONTEXT_OVERFLOW"
    BAD_OUTPUT = "BAD_OUTPUT"
    VALIDATION_FAILED = "VALIDATION_FAILED"
    DEPENDENCY_FAILED = "DEPENDENCY_FAILED"
    PROVIDER_ERROR = "PROVIDER_ERROR"
    RESOURCE_EXHAUSTED = "RESOURCE_EXHAUSTED"
    STORAGE_ERROR = "STORAGE_ERROR"
    # Agent-CLI workers (AGY). Additive; see docs/agy.md.
    CLI_NOT_INSTALLED = "CLI_NOT_INSTALLED"
    UNSUPPORTED_VERSION = "UNSUPPORTED_VERSION"
    UNSUPPORTED_AUTH_MODE = "UNSUPPORTED_AUTH_MODE"
    AUTH_REQUIRED = "AUTH_REQUIRED"
    QUOTA_EXHAUSTED = "QUOTA_EXHAUSTED"
    RATE_LIMITED = "RATE_LIMITED"
    BILLING_POLICY_UNVERIFIED = "BILLING_POLICY_UNVERIFIED"
    UNSAFE_CONFIGURATION = "UNSAFE_CONFIGURATION"
    APPROVAL_REQUIRED = "APPROVAL_REQUIRED"
    PARTIAL_RESULT = "PARTIAL_RESULT"
    PROCESS_FAILED = "PROCESS_FAILED"
    WORKSPACE_CONFLICT = "WORKSPACE_CONFLICT"


#: Default retryability per code. Callers may override per instance (e.g. a 503 is retryable,
#: a 404 model-not-found is not, both map to provider codes).
DEFAULT_RETRYABLE: dict[ErrorCode, bool] = {
    ErrorCode.INVALID_INPUT: False,
    ErrorCode.ACCESS_DENIED: False,
    ErrorCode.MODEL_UNAVAILABLE: False,
    ErrorCode.OVERLOADED: True,
    ErrorCode.TIMEOUT: True,
    ErrorCode.CANCELLED: False,
    ErrorCode.CONTEXT_OVERFLOW: False,
    ErrorCode.BAD_OUTPUT: True,
    ErrorCode.VALIDATION_FAILED: False,
    ErrorCode.DEPENDENCY_FAILED: False,
    ErrorCode.PROVIDER_ERROR: True,
    ErrorCode.RESOURCE_EXHAUSTED: True,
    ErrorCode.STORAGE_ERROR: False,
    ErrorCode.CLI_NOT_INSTALLED: False,
    ErrorCode.UNSUPPORTED_VERSION: False,
    ErrorCode.UNSUPPORTED_AUTH_MODE: False,
    ErrorCode.AUTH_REQUIRED: False,
    ErrorCode.QUOTA_EXHAUSTED: False,
    ErrorCode.RATE_LIMITED: True,
    ErrorCode.BILLING_POLICY_UNVERIFIED: False,
    ErrorCode.UNSAFE_CONFIGURATION: False,
    ErrorCode.APPROVAL_REQUIRED: False,
    ErrorCode.PARTIAL_RESULT: False,
    ErrorCode.PROCESS_FAILED: False,
    ErrorCode.WORKSPACE_CONFLICT: False,
}


class ErrorInfo(BaseModel):
    """Wire form of an error. ``safe_message`` must never contain file contents, secrets or
    absolute host paths: it is returned to the MCP client verbatim."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: ErrorCode
    retryable: bool
    safe_message: str = Field(max_length=2000)


class DelegateError(Exception):
    """The only exception type that crosses module boundaries. Anything else is a bug and is
    mapped to PROVIDER_ERROR/STORAGE_ERROR by the layer that catches it."""

    def __init__(self, code: ErrorCode, safe_message: str, *, retryable: bool | None = None) -> None:
        super().__init__(f"{code}: {safe_message}")
        self.code = code
        self.safe_message = safe_message
        self.retryable = DEFAULT_RETRYABLE[code] if retryable is None else retryable

    def to_info(self) -> ErrorInfo:
        return ErrorInfo(code=self.code, retryable=self.retryable, safe_message=self.safe_message[:2000])

    @classmethod
    def from_info(cls, info: ErrorInfo) -> DelegateError:
        return cls(info.code, info.safe_message, retryable=info.retryable)
