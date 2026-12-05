"""Shared HTTP plumbing for provider adapters: URL policy, cancellation racing and error mapping.

Every failure leaves this module as a ``DelegateError``. ``safe_message`` values are built only from
status codes, model ids and fixed phrases; response bodies (which can echo the prompt) are used for
classification only and never copied into a message.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import re
from collections.abc import Awaitable
from typing import Any
from urllib.parse import urlsplit

import httpx

from multi_agent_delegate.contracts import (
    CancellationToken,
    Clock,
    DelegateError,
    ErrorCode,
    InferenceRequest,
    ProviderSpec,
    SystemClock,
)

#: Lower-bound guard: tokenizers average well under this many characters per token.
MIN_CHARS_PER_TOKEN = 8

_CONTEXT_RE = re.compile(
    r"context[ _-]?(length|size|window|limit)|exceeds?\b.*\bcontext|maximum context|too many tokens"
    r"|prompt is too long|context\b.{0,20}\boverflow",
    re.IGNORECASE,
)
_MODEL_MISSING_RE = re.compile(r"model\b.*\bnot (found|loaded|available)|no such model|unknown model", re.IGNORECASE)
_OVERLOAD_RE = re.compile(r"server busy|too many requests|overloaded|queue (is )?full", re.IGNORECASE)

#: Upper bound for health probes; health must never hang for a full generation timeout.
HEALTH_TIMEOUT_S = 5.0
_CONNECT_TIMEOUT_S = 10.0


def is_loopback_url(base_url: str) -> bool:
    """True if ``base_url`` is http(s) and its host is a loopback address or ``localhost``."""
    parts = urlsplit(base_url)
    if parts.scheme not in ("http", "https"):
        return False
    host = (parts.hostname or "").lower()
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def check_base_url(spec: ProviderSpec) -> str:
    """Validate the configured URL. Non-loopback hosts require ``ProviderSpec.remote``."""
    parts = urlsplit(spec.base_url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise DelegateError(ErrorCode.INVALID_INPUT, f"provider {spec.id!r}: base_url must be an http(s) URL")
    if not spec.remote and not is_loopback_url(spec.base_url):
        raise DelegateError(
            ErrorCode.ACCESS_DENIED,
            f"provider {spec.id!r}: non-loopback base_url requires remote=true in provider config",
        )
    return spec.base_url.rstrip("/")


def error_text(body: bytes) -> str:
    """Best-effort extraction of an error string from a response body, for classification only."""
    try:
        data = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return body[:2000].decode("utf-8", "replace")
    if isinstance(data, dict):
        err = data.get("error", data.get("message", ""))
        if isinstance(err, dict):
            parts = [str(err.get(k, "")) for k in ("message", "code", "type")]
            return " ".join(p for p in parts if p)
        return str(err)
    return ""


def classify_http_error(provider_id: str, status: int, body: bytes, model_id: str | None = None) -> DelegateError:
    """Map an HTTP error status (plus body text, for classification only) to a DelegateError."""
    text = error_text(body)
    subject = f"model {model_id!r}" if model_id else "request"
    where = f"provider {provider_id!r}: {subject}"
    if status in (429, 503) or _OVERLOAD_RE.search(text):
        return DelegateError(ErrorCode.OVERLOADED, f"{where} rejected, server overloaded (HTTP {status})")
    if status == 404 or _MODEL_MISSING_RE.search(text):
        return DelegateError(ErrorCode.MODEL_UNAVAILABLE, f"{where} unavailable on server (HTTP {status})")
    if _CONTEXT_RE.search(text) or status == 413:
        return DelegateError(ErrorCode.CONTEXT_OVERFLOW, f"{where} exceeds the model context window (HTTP {status})")
    if status in (408, 504):
        return DelegateError(ErrorCode.TIMEOUT, f"{where} timed out at server (HTTP {status})")
    if status in (401, 403):
        return DelegateError(
            ErrorCode.PROVIDER_ERROR, f"{where} not authorized by server (HTTP {status})", retryable=False
        )
    if 400 <= status < 500:
        return DelegateError(ErrorCode.PROVIDER_ERROR, f"{where} rejected (HTTP {status})", retryable=False)
    return DelegateError(ErrorCode.PROVIDER_ERROR, f"{where} failed with server error (HTTP {status})", retryable=True)


def bad_output(provider_id: str, what: str) -> DelegateError:
    return DelegateError(ErrorCode.BAD_OUTPUT, f"provider {provider_id!r}: {what}")


class HttpProviderBase:
    """Common constructor and request machinery for HTTP adapters.

    ``client`` may be shared between providers; it is only closed by ``aclose`` when this provider
    created it.
    """

    def __init__(
        self,
        spec: ProviderSpec,
        client: httpx.AsyncClient | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._spec = spec
        self._base_url = check_base_url(spec)
        self._owns_client = client is None
        self._client = client if client is not None else httpx.AsyncClient()
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._timeout = httpx.Timeout(spec.request_timeout_s, connect=min(_CONNECT_TIMEOUT_S, spec.request_timeout_s))
        self._health_timeout = httpx.Timeout(min(HEALTH_TIMEOUT_S, spec.request_timeout_s))

    def __repr__(self) -> str:  # never expose headers/keys
        return f"{type(self).__name__}(id={self._spec.id!r}, base_url={self._base_url!r}, remote={self._spec.remote})"

    @property
    def provider_id(self) -> str:
        return self._spec.id

    @property
    def remote(self) -> bool:
        return self._spec.remote

    @property
    def spec(self) -> ProviderSpec:
        return self._spec

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        return {}

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        cancellation: CancellationToken | None = None,
        http_timeout: httpx.Timeout | None = None,
        model_id: str | None = None,
    ) -> Any:
        """Send one request and return the decoded JSON body.

        Cancellation aborts the in-flight HTTP request (the request task is cancelled, which
        closes the connection) and raises CANCELLED. Outer task cancellation propagates as
        ``asyncio.CancelledError`` after the request has been torn down.
        """
        coro = self._client.request(
            method,
            self._base_url + path,
            json=json_body,
            headers=self._headers(),
            timeout=http_timeout or self._timeout,
        )
        response = await self._race(coro, cancellation, model_id)
        if response.status_code >= 400:
            raise classify_http_error(self.provider_id, response.status_code, response.content, model_id)
        try:
            return response.json()
        except (ValueError, UnicodeDecodeError) as exc:
            raise bad_output(self.provider_id, f"malformed JSON body from {path}") from exc

    async def _race(
        self,
        coro: Awaitable[httpx.Response],
        cancellation: CancellationToken | None,
        model_id: str | None,
    ) -> httpx.Response:
        if cancellation is None:
            return await self._guard(coro, model_id)
        if cancellation.cancelled:
            close = getattr(coro, "close", None)
            if close is not None:
                close()
            cancellation.raise_if_cancelled()
        request_task = asyncio.ensure_future(self._guard(coro, model_id))
        cancel_task = asyncio.ensure_future(cancellation.wait())
        try:
            await asyncio.wait({request_task, cancel_task}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (request_task, cancel_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(request_task, cancel_task, return_exceptions=True)
        if cancellation.cancelled:
            raise DelegateError(ErrorCode.CANCELLED, f"provider {self.provider_id!r}: request cancelled")
        return request_task.result()

    async def _guard(self, coro: Awaitable[httpx.Response], model_id: str | None) -> httpx.Response:
        where = f"provider {self.provider_id!r}"
        try:
            return await coro
        except httpx.TimeoutException as exc:
            raise DelegateError(ErrorCode.TIMEOUT, f"{where}: request timed out") from exc
        except httpx.ConnectError as exc:
            raise DelegateError(ErrorCode.PROVIDER_ERROR, f"{where}: connection failed", retryable=True) from exc
        except httpx.TransportError as exc:
            raise DelegateError(ErrorCode.PROVIDER_ERROR, f"{where}: transport error", retryable=True) from exc
        except httpx.HTTPError as exc:
            raise DelegateError(ErrorCode.PROVIDER_ERROR, f"{where}: HTTP error", retryable=True) from exc

    def _preflight(self, request: InferenceRequest) -> None:
        """Reject requests that certainly cannot fit before sending anything.

        The prompt estimate is a deliberate *lower bound* (``MIN_CHARS_PER_TOKEN`` chars per token is
        more than real tokenizers average), so this never rejects a prompt that would fit; precise
        budgeting is the context layer's job. Ollama silently truncates over-long prompts, so this
        guard is the only reliable signal for gross overflow there.
        """
        where = f"provider {self.provider_id!r}: model {request.model_id!r}"
        if request.max_output_tokens >= request.context_tokens:
            raise DelegateError(ErrorCode.CONTEXT_OVERFLOW, f"{where} output budget must be below the context window")
        chars = sum(len(m.content) for m in request.messages)
        if chars // MIN_CHARS_PER_TOKEN + request.max_output_tokens > request.context_tokens:
            raise DelegateError(ErrorCode.CONTEXT_OVERFLOW, f"{where} prompt cannot fit the context window")


def read_api_key(env_name: str | None) -> str | None:
    if not env_name:
        return None
    value = os.environ.get(env_name)
    return value or None


def as_int(value: Any) -> int | None:
    """Non-negative int or None. Booleans and garbage are treated as unknown, never as zero."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return int(value) if value >= 0 else None


def ns_to_ms(value: Any) -> float | None:
    n = as_int(value)
    return None if n is None else n / 1_000_000.0


def as_ms(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float) or value < 0:
        return None
    return float(value)


def as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}
