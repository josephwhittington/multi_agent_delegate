"""Output and patch validation (workstream W4; see docs/validation.md).

Public API:
- ``JsonOutputParser``: ``contracts.OutputParser`` for JSON model replies.
- ``OutputValidator``: ``contracts.Validator`` (kind, schema, evidence, patch safety, profiles).
- ``check_overlap`` / ``check_patch`` / ``apply_to_copy`` / ``parse_unified_diff``: patch tools.
- ``run_profile``: isolated (process-tree-killing, env-sanitised, shell-free) command runner.
- ``check_supported`` / ``validate_instance``: strict JSON Schema subset.

This package imports only ``multi_agent_delegate.contracts``.
"""

from .evidence import check_evidence
from .json_schema import check_supported, validate_instance
from .parser import JsonOutputParser
from .patch import (
    DenyMatcher,
    ParsedPatch,
    PatchLimits,
    apply_to_copy,
    check_overlap,
    check_patch,
    parse_unified_diff,
    patched_copy,
    remove_tree,
    render_patch,
)
from .runner import ProfileRun, run_profile, run_profile_detailed
from .validator import OutputValidator

__all__ = [
    "DenyMatcher",
    "JsonOutputParser",
    "OutputValidator",
    "ParsedPatch",
    "PatchLimits",
    "ProfileRun",
    "apply_to_copy",
    "check_evidence",
    "check_overlap",
    "check_patch",
    "check_supported",
    "parse_unified_diff",
    "patched_copy",
    "remove_tree",
    "render_patch",
    "run_profile",
    "run_profile_detailed",
    "validate_instance",
]
