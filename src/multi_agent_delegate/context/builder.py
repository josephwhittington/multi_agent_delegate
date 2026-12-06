"""``WorkspaceContextBuilder``: the concrete ``contracts.ContextBuilder`` (spec §7, T05).

Two phases per request:

1. **Authorize** every requested path without opening any file: normalise, secret/deny check on
   the requested name, ``lstat`` walk (symlink/junction policy, root containment), secret/deny
   check on the canonical on-disk name. Any policy violation aborts the whole request with
   ACCESS_DENIED, so a single hostile path means no file content is read at all.
2. **Read** authorized files in sorted order: ``.gitignore`` filter, identity-checked open, byte
   caps, binary detection, token budget. Everything skipped is listed in ``omitted_items``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from multi_agent_delegate.contracts import AppConfig, DelegateError, ErrorCode
from multi_agent_delegate.contracts.models import ContextBundle, Evidence, OmittedItem, TaskRequest, TokenCountSource

from .chunking import Chunk, iter_chunks, largest_fitting, render_block, split_lines
from .paths import ResolvedPath, Workspace, WorkspaceRegistry, normalize_relative_path, resolve_path
from .patterns import GitignoreMatcher, match_patterns
from .safeio import FileRead, decode_prefix, read_checked
from .tokens import DEFAULT_ESTIMATOR, TokenEstimator

#: Files larger than this are not even hashed (reason ``oversize``).
DEFAULT_MAX_HASH_BYTES = 256 * 1024 * 1024
#: ``.gitignore`` files larger than this are ignored.
MAX_GITIGNORE_BYTES = 1024 * 1024

OmitReason = Literal["budget", "binary", "oversize", "secret", "denied", "ignored", "missing", "truncated", "duplicate"]


@dataclass(frozen=True)
class ChunkedFile:
    """Result of ``WorkspaceContextBuilder.chunk_file``. ``chunks`` is empty when the file was
    omitted; ``omitted`` then says why. A truncated file has chunks *and* a ``truncated`` omission."""

    path: str
    chunks: tuple[Chunk, ...]
    content_sha256: str | None
    total_lines: int | None
    omitted: OmittedItem | None = None


@dataclass
class _Included:
    rel: str
    block: str
    evidence: Evidence | None
    sha256: str
    nbytes: int


class WorkspaceContextBuilder:
    """Builds bounded, evidence-bearing context from configured workspaces.

    ``config.workspaces`` are canonicalised at construction; a bad root (missing, UNC/device,
    relative, nested/overlapping, duplicate id) raises INVALID_INPUT immediately.
    """

    def __init__(
        self,
        config: AppConfig,
        estimator: TokenEstimator | None = None,
        *,
        max_hash_bytes: int = DEFAULT_MAX_HASH_BYTES,
    ) -> None:
        self._registry = WorkspaceRegistry(config.workspaces)
        self._estimator = estimator or DEFAULT_ESTIMATOR
        self._max_hash_bytes = max_hash_bytes

    @property
    def registry(self) -> WorkspaceRegistry:
        return self._registry

    @property
    def estimator(self) -> TokenEstimator:
        return self._estimator

    # ------------------------------------------------------------ protocol

    async def build(self, request: TaskRequest, budget_tokens: int) -> ContextBundle:
        return await asyncio.to_thread(self.build_sync, request, budget_tokens)

    def build_sync(self, request: TaskRequest, budget_tokens: int) -> ContextBundle:
        if budget_tokens < 0:
            raise DelegateError(ErrorCode.INVALID_INPUT, "budget_tokens must be >= 0")
        ws = self._registry.get(request.workspace_id)
        omitted: list[OmittedItem] = []
        # Remote-bound requests additionally exclude agent/tool configuration surfaces.
        plans = self._authorize(ws, request.relative_paths, omitted, remote=request.allow_remote)

        gitignore = self._gitignore(ws)
        est = self._estimator
        included: list[_Included] = []
        used_tokens = 0
        used_bytes = 0
        for r in plans:
            skip = self._pre_read_skip(ws, r, gitignore)
            if skip is not None:
                omitted.append(skip)
                continue
            remaining_bytes = ws.spec.max_total_bytes - used_bytes
            if remaining_bytes <= 0:
                omitted.append(OmittedItem(path=r.rel, reason="budget", detail="max_total_bytes reached"))
                continue
            cap = min(ws.spec.max_file_bytes, remaining_bytes)
            fr = self._read(ws, r, cap)
            if fr is None:
                omitted.append(OmittedItem(path=r.rel, reason="missing", detail="file disappeared"))
                continue
            text = decode_prefix(fr)
            if text is None:
                omitted.append(OmittedItem(path=r.rel, reason="binary"))
                continue
            lines = split_lines(text)
            byte_truncated = fr.truncated

            def render(k: int, r: ResolvedPath = r, lines: list[str] = lines, fr: FileRead = fr) -> str:
                trunc = k < len(lines) or fr.truncated
                return render_block("FILE", r.rel, lines[:k], 1, fr.total_lines, fr.sha256, truncated=trunc)

            def fits(k: int, render: Callable[[int], str] = render, used: int = used_tokens) -> bool:
                return used + est.estimate(render(k)) <= budget_tokens

            if fits(len(lines)):
                k = len(lines)
            else:
                k = largest_fitting(1, len(lines) - 1, fits)
                if k < 1:
                    omitted.append(OmittedItem(path=r.rel, reason="budget", detail="does not fit token budget"))
                    continue
            block = render(k)
            used_tokens += est.estimate(block)
            kept = lines[:k]
            nbytes = sum(len(ln.encode("utf-8")) + 1 for ln in kept)  # conservative: counts every "\n"
            used_bytes += nbytes
            ev = (
                Evidence(path=r.rel, start_line=1, end_line=k, content_sha256=fr.sha256) if k else None
            )  # empty file: nothing to cite
            included.append(_Included(r.rel, block, ev, fr.sha256, nbytes))
            if k < len(lines) or byte_truncated:
                why = "token budget reached" if k < len(lines) else f"byte cap of {cap} reached"
                omitted.append(
                    OmittedItem(
                        path=r.rel,
                        reason="truncated",
                        detail=f"included lines 1-{k} of {fr.total_lines}; {why}",
                    )
                )

        # Invariant for any monotone estimator: the whole content fits the budget.
        content = "".join(i.block for i in included)
        while included and est.estimate(content) > budget_tokens:  # pragma: no cover - non-subadditive estimators
            dropped = included.pop()
            omitted = [o for o in omitted if not (o.path == dropped.rel and o.reason == "truncated")]
            omitted.append(OmittedItem(path=dropped.rel, reason="budget", detail="does not fit token budget"))
            content = "".join(i.block for i in included)

        if request.relative_paths and not included and any(o.reason == "budget" for o in omitted):
            raise DelegateError(ErrorCode.CONTEXT_OVERFLOW, "no requested file fits the context budget")

        omitted.sort(key=lambda o: o.path)  # stable: keeps per-path insertion order
        return ContextBundle(
            content=content,
            evidence=tuple(i.evidence for i in included if i.evidence is not None),
            estimated_tokens=est.estimate(content),
            omitted_items=tuple(omitted),
            file_hashes={i.rel: i.sha256 for i in included},
            token_count_source=TokenCountSource.ESTIMATED,
        )

    # ------------------------------------------------------------ chunking (Flow B)

    async def chunk_file(
        self, workspace_id: str, relative_path: str, chunk_tokens: int, *, max_bytes: int | None = None
    ) -> ChunkedFile:
        return await asyncio.to_thread(self.chunk_file_sync, workspace_id, relative_path, chunk_tokens, max_bytes)

    def chunk_file_sync(
        self, workspace_id: str, relative_path: str, chunk_tokens: int, max_bytes: int | None = None
    ) -> ChunkedFile:
        """Read one file under the same policy as ``build`` and split it into line-ranged chunks of at
        most ``chunk_tokens``. ``max_bytes`` defaults to ``max_file_bytes`` and is capped by
        ``max_total_bytes``."""
        if chunk_tokens < 1:
            raise DelegateError(ErrorCode.INVALID_INPUT, "chunk_tokens must be >= 1")
        ws = self._registry.get(workspace_id)
        omitted: list[OmittedItem] = []
        plans = self._authorize(ws, (relative_path,), omitted)
        rel = normalize_relative_path(relative_path)
        if not plans:
            return ChunkedFile(rel, (), None, None, omitted[0])
        r = plans[0]
        skip = self._pre_read_skip(ws, r, self._gitignore(ws))
        if skip is not None:
            return ChunkedFile(rel, (), None, None, skip)
        cap = min(max_bytes or ws.spec.max_file_bytes, ws.spec.max_total_bytes)
        fr = self._read(ws, r, cap)
        if fr is None:
            return ChunkedFile(rel, (), None, None, OmittedItem(path=rel, reason="missing", detail="file disappeared"))
        text = decode_prefix(fr)
        if text is None:
            return ChunkedFile(rel, (), fr.sha256, fr.total_lines, OmittedItem(path=rel, reason="binary"))
        chunks = tuple(
            iter_chunks(
                text,
                path=rel,
                content_sha256=fr.sha256,
                chunk_tokens=chunk_tokens,
                estimator=self._estimator,
                total_lines=fr.total_lines,
            )
        )
        trunc = None
        if fr.truncated:
            last = chunks[-1].end_line if chunks else 0
            trunc = OmittedItem(
                path=rel,
                reason="truncated",
                detail=f"included lines 1-{last} of {fr.total_lines}; byte cap of {cap} reached",
            )
        return ChunkedFile(rel, chunks, fr.sha256, fr.total_lines, trunc)

    # ------------------------------------------------------------ internals

    def _classify_name(self, ws: Workspace, rel: str, remote: bool = False) -> OmittedItem | None:
        if match_patterns(ws.spec.secret_patterns, rel):
            return OmittedItem(path=rel, reason="secret", detail="matches a secret pattern; not read")
        if match_patterns(ws.spec.extra_deny_patterns, rel):
            return OmittedItem(path=rel, reason="denied", detail="matches a deny pattern; not read")
        if remote and match_patterns(ws.spec.remote_deny_patterns, rel):
            return OmittedItem(path=rel, reason="denied", detail="agent/tool configuration is never sent remotely")
        return None

    def _authorize(
        self, ws: Workspace, paths: tuple[str, ...], omitted: list[OmittedItem], *, remote: bool = False
    ) -> list[ResolvedPath]:
        """Phase 1. Opens nothing. Raises on any policy violation."""
        norms = sorted({normalize_relative_path(p) for p in paths})
        plans: list[ResolvedPath] = []
        seen: dict[tuple[int, int], str] = {}
        for rel in norms:
            item = self._classify_name(ws, rel, remote)
            if item is not None:
                omitted.append(item)
                continue
            resolved = resolve_path(ws, rel)
            if resolved is None:
                omitted.append(OmittedItem(path=rel, reason="missing"))
                continue
            item = self._classify_name(ws, resolved.canonical_rel, remote)
            if item is not None:
                omitted.append(item.model_copy(update={"path": rel}))
                continue
            key = (resolved.identity.dev, resolved.identity.ino)
            if resolved.identity.ino and key in seen:
                omitted.append(OmittedItem(path=rel, reason="duplicate", detail=f"same file as {seen[key]!r}"))
                continue
            seen[key] = rel
            plans.append(resolved)
        return plans

    def _gitignore(self, ws: Workspace) -> GitignoreMatcher | None:
        if not ws.spec.respect_gitignore:
            return None

        def load(dir_rel: str) -> str | None:
            rel = f"{dir_rel}/.gitignore" if dir_rel else ".gitignore"
            try:
                resolved = resolve_path(ws, rel)
                if resolved is None or resolved.via_link:
                    return None
                fr = self._read(ws, resolved, MAX_GITIGNORE_BYTES)
            except DelegateError:
                return None  # a hostile .gitignore never breaks or widens access
            if fr is None or fr.truncated:
                return None
            return fr.prefix.decode("utf-8", errors="replace")

        return GitignoreMatcher(load)

    def _pre_read_skip(self, ws: Workspace, r: ResolvedPath, gitignore: GitignoreMatcher | None) -> OmittedItem | None:
        if gitignore is not None and (gitignore.is_ignored(r.rel) or gitignore.is_ignored(r.canonical_rel)):
            return OmittedItem(path=r.rel, reason="ignored", detail="matches .gitignore")
        if r.identity.size > self._max_hash_bytes:
            return OmittedItem(path=r.rel, reason="oversize", detail=f"{r.identity.size} bytes exceeds hash limit")
        return None

    def _read(self, ws: Workspace, r: ResolvedPath, cap: int) -> FileRead | None:
        """Identity-checked read followed by a re-resolution that must yield the same file."""
        try:
            fr = read_checked(r.open_path, r.identity, cap, nofollow=not r.via_link, label=r.rel)
        except FileNotFoundError:
            return None
        except OSError:
            raise DelegateError(ErrorCode.ACCESS_DENIED, f"cannot open: {r.rel!r}") from None
        again = resolve_path(ws, r.rel)
        if again is None or (again.identity.dev, again.identity.ino) != (r.identity.dev, r.identity.ino):
            raise DelegateError(ErrorCode.ACCESS_DENIED, f"file changed while reading: {r.rel!r}")
        return fr
