"""Workspace/context security (W2): the concrete ``ContextBuilder`` and its helpers.

See docs/context.md for the threat model and residual risks.
"""

from .builder import ChunkedFile, WorkspaceContextBuilder
from .chunking import Chunk, iter_chunks, render_block, split_lines
from .paths import (
    FileIdentity,
    ResolvedPath,
    Workspace,
    WorkspaceRegistry,
    is_reserved_name,
    normalize_relative_path,
    resolve_path,
)
from .patterns import GitignoreMatcher, match_patterns, parse_gitignore
from .redaction import REDACTION_RULES, redact
from .tokens import DEFAULT_ESTIMATOR, CharRatioEstimator, TokenEstimator

__all__ = [
    "DEFAULT_ESTIMATOR",
    "REDACTION_RULES",
    "CharRatioEstimator",
    "Chunk",
    "ChunkedFile",
    "FileIdentity",
    "GitignoreMatcher",
    "ResolvedPath",
    "TokenEstimator",
    "Workspace",
    "WorkspaceContextBuilder",
    "WorkspaceRegistry",
    "is_reserved_name",
    "iter_chunks",
    "match_patterns",
    "normalize_relative_path",
    "parse_gitignore",
    "redact",
    "render_block",
    "resolve_path",
    "split_lines",
]
