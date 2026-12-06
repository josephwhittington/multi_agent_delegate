"""Bounded JSON formatting of service results for MCP responses (spec §4).

Rules:
- The serialized response is bounded by ``max_return_tokens`` (estimate: ceil(chars / 3)).
- Free-text fields may be shortened, always with an explicit ``warnings`` entry naming the field
  and the original/kept length.
- Structured payloads (extract data, patch diff, review findings, log clusters, code, evidence)
  are never cut. If they do not fit, they are removed whole and replaced by a warning plus an
  ``omitted`` reference (job_id and artifact list) so the caller can retrieve them another way.
- Errors are structured ``{"status", "error": {code, retryable, safe_message}}`` objects.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Any

from pydantic import ValidationError

from multi_agent_delegate.contracts import DelegateError, ErrorCode, ErrorInfo
from multi_agent_delegate.contracts.models import BatchResult, TaskResult

NOTICE = (
    "Produced by a delegated worker model (local, or a remote worker named by provider_id). Unverified "
    "beyond the validation checks listed here. This response enters the caller's (Claude's) context."
)
TRUNCATION_MARK = "...[truncated]"
#: Shortest a free-text field is cut to before structured payloads are dropped instead.
MIN_TEXT_CHARS = 200
_WARNING_RESERVE = 260

Path_ = tuple[str | int, ...]

#: Free-text fields per output kind (may be shortened with a warning).
_TEXT_FIELDS: dict[str, tuple[str, ...]] = {
    "summary": ("summary",),
    "explanation": ("explanation",),
    "text": ("text",),
    "review": ("summary",),
    "log_analysis": ("summary",),
    "classify": ("rationale",),
    "patch": ("description",),
}
#: Structured payload fields per output kind (never shortened, only omitted whole).
_STRUCTURED_FIELDS: dict[str, tuple[str, ...]] = {
    "extract": ("data",),
    "patch": ("diff", "expected_hashes"),
    "review": ("findings",),
    "log_analysis": ("clusters",),
    "code": ("code",),
    "summary": ("key_points",),
    "classify": ("labels",),
}


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / 3)


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


# ---------------------------------------------------------------- errors


def error_payload(code: ErrorCode, safe_message: str, *, retryable: bool | None = None, **extra: Any) -> dict[str, Any]:
    err = DelegateError(code, safe_message, retryable=retryable).to_info()
    status = "cancelled" if code is ErrorCode.CANCELLED else "failed"
    return {"status": status, "error": err.model_dump(mode="json"), **extra}


def error_from_exception(exc: BaseException) -> dict[str, Any]:
    if isinstance(exc, DelegateError):
        info: ErrorInfo = exc.to_info()
        return error_payload(info.code, info.safe_message, retryable=info.retryable)
    if isinstance(exc, ValidationError):
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}"
            for e in exc.errors(include_input=False, include_url=False)
        )
        return error_payload(ErrorCode.INVALID_INPUT, f"invalid request: {problems}"[:2000])
    if isinstance(exc, TimeoutError):
        return error_payload(ErrorCode.TIMEOUT, "the task did not finish within its deadline")
    return error_payload(ErrorCode.PROVIDER_ERROR, "internal error in multi_agent_delegate; see server stderr log")


# ---------------------------------------------------------------- path helpers


def _get(obj: Any, path: Path_) -> Any:
    for p in path:
        obj = obj[p]
    return obj


def _set(obj: Any, path: Path_, value: Any) -> None:
    _get(obj, path[:-1])[path[-1]] = value


def _name(path: Path_) -> str:
    out = ""
    for p in path:
        out += f"[{p}]" if isinstance(p, int) else (f".{p}" if out else p)
    return out


def _text_paths(d: dict[str, Any]) -> list[Path_]:
    paths: list[Path_] = []
    out = d.get("output")
    if isinstance(out, dict):
        for f in _TEXT_FIELDS.get(str(out.get("kind")), ()):
            if isinstance(out.get(f), str):
                paths.append(("output", f))
    for i, rep in enumerate(d.get("validation") or ()):
        for j, chk in enumerate(rep.get("checks") or ()):
            if isinstance(chk.get("detail"), str):
                paths.append(("validation", i, "checks", j, "detail"))
    if isinstance(d.get("escalation_reason"), str):
        paths.append(("escalation_reason",))
    return paths


def _structured_paths(d: dict[str, Any]) -> list[Path_]:
    paths: list[Path_] = []
    out = d.get("output")
    if isinstance(out, dict):
        for f in _STRUCTURED_FIELDS.get(str(out.get("kind")), ()):
            if f in out:
                paths.append(("output", f))
    for key in ("evidence", "validation", "artifacts"):
        if d.get(key):
            paths.append((key,))
    return paths


def _fits(d: dict[str, Any], max_tokens: int) -> bool:
    return estimate_tokens(dumps(d)) <= max_tokens


def _shorten_texts(d: dict[str, Any], max_tokens: int, warnings: list[str]) -> dict[str, Any]:
    """Cut every free-text field to a common cap (binary search) until the payload fits, or down
    to ``MIN_TEXT_CHARS``. Returns the new dict; ``warnings`` gets one entry per field cut."""
    paths = [p for p in _text_paths(d) if len(_get(d, p)) > MIN_TEXT_CHARS]
    if not paths:
        return d
    originals = {p: _get(d, p) for p in paths}

    def apply(cap: int) -> dict[str, Any]:
        cand: dict[str, Any] = json.loads(dumps(d))
        cut = 0
        for p, text in originals.items():
            if len(text) > cap:
                _set(cand, p, text[: max(0, cap - len(TRUNCATION_MARK))] + TRUNCATION_MARK)
                cut += 1
        # Reserve room for the warnings that will be added for each cut field.
        cand["warnings"] = [*warnings, *(["x" * _WARNING_RESERVE] * cut)]
        return cand

    lo, hi = MIN_TEXT_CHARS, max(len(t) for t in originals.values())
    if _fits(apply(hi), max_tokens):  # pragma: no cover - caller only calls when not fitting
        return d
    best = lo
    while lo <= hi:
        mid = (lo + hi) // 2
        if _fits(apply(mid), max_tokens):
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    result = apply(best)
    result["warnings"] = warnings
    for p, text in originals.items():
        kept = len(_get(result, p))
        if kept < len(text):
            warnings.append(
                f"{_name(p)} shortened from {len(text)} to {kept} chars to fit the "
                f"{max_tokens}-token response limit (free text only; nothing structured was cut)"
            )
    return result


def _omit_structured(d: dict[str, Any], max_tokens: int, warnings: list[str]) -> dict[str, Any]:
    """Remove structured payloads whole, largest first, until it fits."""
    paths = sorted(_structured_paths(d), key=lambda p: len(dumps(_get(d, p))), reverse=True)
    omitted: list[dict[str, Any]] = d.setdefault("omitted", [])
    for p in paths:
        if _fits(d, max_tokens):
            break
        size = len(dumps(_get(d, p)))
        parent = _get(d, p[:-1])
        del parent[p[-1]]
        ref = {"job_id": d.get("job_id"), "artifacts": [a.get("path") for a in d.get("artifacts") or ()]}
        if d.get("artifact_refs"):
            ref["artifact_refs"] = list(d["artifact_refs"])
        omitted.append({"field": _name(p), "chars": size, "reference": ref})
        warnings.append(
            f"{_name(p)} ({size} chars) omitted, not truncated: it exceeds the {max_tokens}-token "
            f"response limit; retrieve it by job_id={d.get('job_id')!r} or the listed artifacts"
            + (" (get_artifact)" if d.get("artifact_refs") else "")
        )
    if not omitted:
        del d["omitted"]
    return d


#: Run metadata that may be dropped (with one warning) before falling back to status only.
_METADATA_FIELDS = (
    "usage",
    "timing",
    "quota",
    "schema_version",
    "attempts",
    "cache_hit",
    "model_digest",
    "provider_id",
)


def _drop_metadata(d: dict[str, Any], max_tokens: int, warnings: list[str]) -> dict[str, Any]:
    dropped = [k for k in _METADATA_FIELDS if k in d]
    for k in dropped:
        del d[k]
    if dropped:
        warnings.append(f"run metadata ({', '.join(dropped)}) dropped to fit the {max_tokens}-token limit")
    return d


def _status_only(d: dict[str, Any], max_tokens: int, n_warnings: int) -> dict[str, Any]:
    """Last resort: identity, status and error. Guaranteed tiny except for pathological ids."""
    keep: dict[str, Any] = {k: d[k] for k in ("status", "task_id", "job_id", "artifact_refs") if k in d}
    if "error" in d:
        err = dict(d["error"])
        msg = str(err.get("safe_message", ""))
        if len(msg) > 120:
            err["safe_message"] = msg[:100] + TRUNCATION_MARK
        keep["error"] = err
    keep["warnings"] = [f"reduced to status only to fit the {max_tokens}-token limit; {n_warnings} warning(s) dropped"]
    for extra in ("notice", "omitted"):
        if extra in d and _fits({**keep, extra: d[extra]}, max_tokens):
            keep[extra] = d[extra]
    return keep


def _bound(d: dict[str, Any], max_tokens: int) -> dict[str, Any]:
    warnings: list[str] = list(d.get("warnings") or [])
    d["warnings"] = warnings
    steps = (_shorten_texts, _omit_structured, _drop_metadata)
    for step in steps:
        if _fits(d, max_tokens):
            break
        d = step(d, max_tokens, warnings)
        d["warnings"] = warnings
    if not _fits(d, max_tokens):
        d = _status_only(d, max_tokens, len(warnings))
    if not d.get("warnings"):
        d.pop("warnings", None)
    return d


# ---------------------------------------------------------------- public API


def result_dict(result: TaskResult, max_tokens: int) -> dict[str, Any]:
    d: dict[str, Any] = result.model_dump(mode="json", exclude_none=True)
    for key in ("evidence", "validation", "artifacts"):  # empty lists carry no information
        if d.get(key) == []:
            del d[key]
    d["notice"] = NOTICE
    return _bound(d, max_tokens)


def format_result(result: TaskResult, max_tokens: int) -> str:
    return dumps(result_dict(result, max_tokens))


def format_batch(batch: BatchResult, max_tokens: int) -> str:
    n = max(1, len(batch.results))
    shell: dict[str, Any] = {
        "batch_id": batch.batch_id,
        "metrics": batch.metrics.model_dump(mode="json", exclude_none=True),
        "notice": NOTICE,
        "results": [],
    }
    per = max(100, (max_tokens - estimate_tokens(dumps(shell))) // n)
    results = [_strip_notice(result_dict(r, per)) for r in batch.results]
    shell["results"] = results
    warnings: list[str] = []
    # Still too big (per-result floor): drop whole outputs of the largest results, keeping order,
    # ids and statuses intact.
    order = sorted(range(len(results)), key=lambda i: len(dumps(results[i])), reverse=True)
    for i in order:
        if _fits(shell, max_tokens):
            break
        r = results[i]
        for key in ("output", "evidence", "validation"):
            if key in r:
                del r[key]
                warnings.append(
                    f"results[{i}].{key} omitted, not truncated, to fit the {max_tokens}-token limit; "
                    f"retrieve by job_id={r.get('job_id')!r}"
                )
    if warnings:
        shell["warnings"] = warnings
    return dumps(shell)


def _strip_notice(d: dict[str, Any]) -> dict[str, Any]:
    d.pop("notice", None)
    return d


def format_json(obj: Any, max_tokens: int, *, list_key: str | None = None) -> str:
    """Bound a generic JSON response (model lists, stats). Lists are cut by whole items with a
    warning, never mid-item."""
    text = dumps(obj)
    if estimate_tokens(text) <= max_tokens or list_key is None or not isinstance(obj, dict):
        return text
    items: Sequence[Any] = obj[list_key]
    total = len(items)
    kept = list(items)
    while kept and estimate_tokens(dumps({**obj, list_key: kept, "warnings": ["x" * 120]})) > max_tokens:
        kept.pop()
    return dumps(
        {
            **obj,
            list_key: kept,
            "warnings": [f"{list_key}: showing {len(kept)} of {total} whole items to fit the {max_tokens}-token limit"],
        }
    )
