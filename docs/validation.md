# Output and patch validation (W4)

Package: `multi_agent_delegate.validation` (imports only `multi_agent_delegate.contracts`).

## Public API

| Object | Purpose |
|---|---|
| `JsonOutputParser()` | `contracts.OutputParser`. Raw model text -> typed `TaskOutput`. |
| `OutputValidator(config: AppConfig, workspace_root: Callable[[str], Path], *, patch_limits=None, clock=None, copy_excludes=DEFAULT_COPY_EXCLUDES, temp_parent=None)` | `contracts.Validator`. |
| `check_patch(patch, workspace, root, *, base_hashes=None, limits=None) -> PatchCheckResult` | Static, read-only patch safety checks, ending with `patch_applies`. |
| `dry_run_problems(parsed, root) -> list[str]` | In-memory replay of every hunk against the current files (P1-1). Writes, copies and runs nothing. |
| `check_overlap(patches) -> ValidationCheck` | Flow E: fails if two patches touch the same file. |
| `apply_to_copy(root, patch, *, excludes, temp_parent, deny, limits) -> Path` / `patched_copy(...)` | Apply a patch to a fresh temp copy. The caller removes it with `remove_tree`. |
| `parse_unified_diff(text) -> ParsedPatch` / `render_patch(parsed) -> str` | Diff model. |
| `run_profile(profile, cwd, cancellation, clock=None) -> ValidationCheck` / `run_profile_detailed(...) -> ProfileRun` | Runs a configured command. |
| `check_supported(schema)` / `validate_instance(instance, schema) -> list[str]` | Strict JSON Schema subset. |

## Parser (Flow F)

1. Reasoning blocks are removed: `<think>`, `<thinking>` and `<reasoning>`. If only a closing tag is present (the template opened the block), everything before it is dropped. If an opening tag is never closed (truncated reasoning), everything after it is dropped.
2. The parser tries these candidates in order: the whole text, then ```` ```json ```` fences, then any other fence, then the first balanced `{...}` (string-aware, bounded scan).
3. The first JSON object found must have `kind == EXPECTED_OUTPUT_KIND[task_type]`. If `kind` is missing, the expected kind is filled in. Any other kind is rejected.
4. Every failure raises `DelegateError(BAD_OUTPUT, retryable=True)`. The message names only locations and error types and echoes at most about 24 characters of model text.
5. `repair_prompt` contains the error (at most 400 characters), the expected JSON schema and at most 2 KB of the previous reply with reasoning removed. That echo is marked as reference data.
6. `output_json_schema` inlines `$defs`. For extract tasks it embeds `request.output_schema` as `data`, after `check_supported`, which raises INVALID_INPUT for unsupported constructs.

## JSON Schema subset

Supported keywords:
- `type` (a single type or a list), `properties`, `required`
- `additionalProperties` (boolean only), `items` (a single schema)
- `enum`, `const`, `minimum`, `maximum`, `minLength`, `maxLength`, `minItems`, `maxItems`
- the annotations `title` and `description`, plus `$schema` at the root

Every other keyword raises INVALID_INPUT and is never silently ignored. Examples: `$ref`, `oneOf`/`anyOf`/`allOf`/`not`, `pattern`, `patternProperties`, `format`, `if`/`then`, tuple `items`, `prefixItems`, `default`.

Limits: nesting depth 32, 2000 schema nodes, 1000 enum values.

JSON semantics apply: booleans are never numbers, and `integer` accepts `1.0`.

## Validator checks

| Check | Repairable | Notes |
|---|---|---|
| `output_kind` | yes | |
| `non_empty` | yes | Review and log outputs need findings/clusters or a summary. |
| `output_schema_supported` | **no** | The request's schema is outside the subset. |
| `output_schema` | yes | Extract `data` against `request.output_schema`. |
| `evidence_present` | yes | Every finding and cluster cites at least one location. |
| `evidence_grounded` | yes | Path, `content_sha256` and line range must match `ContextBundle.evidence`. Model confidence or `uncertainty` is never proof. |
| `patch_parse` | yes | Malformed diff. |
| `patch_size`, `patch_binary`, `patch_limits`, `patch_paths`, `patch_forbidden`, `patch_containment`, `patch_base_hashes` | **no** | |
| `patch_applies` | **no** | Runs for **every** patch, trusted workspace or not, once the earlier checks pass: each file section is replayed in memory against the current bytes, and later sections see earlier ones (create then modify, rename then modify, modify after delete). Nothing is written. A diff that does not apply escalates. |
| `workspace`, `validation_profile`, `workspace_trusted` | **no** | An untrusted workspace with a requested profile fails here. It never executes and never raises. |
| `patch_apply`, `profile:<name>` | **no** | Only with a validation profile on a trusted workspace: the patch is applied to a temp copy and the profile runs there. Since `patch_applies`, a non-applying diff is normally caught before this stage. |

`repairable` is true only if every failing check is in the repairable set.

## Patch safety

### Paths

Every path is checked: both sides, plus rename and copy sources and targets. A path is rejected if it:
- is absolute, or is a `C:` drive path, a UNC path (`\\server\x`) or a device path (`\\?\`);
- contains `..`, control characters, or the characters `<>"|?*:` (this also blocks NTFS alternate data streams);
- has a trailing dot or space, or a leading space;
- uses a reserved device name (`CON`, `NUL`, `COM1`, and so on);
- looks like an 8.3 short name (`GIT~1`);
- is quoted.

### Forbidden paths

The forbidden list is `WorkspaceSpec.secret_patterns` + `extra_deny_patterns` + `.git`.

- Matching is case-insensitive and works at any depth. A pattern without `/` matches any single path segment.
- `**` spans directories.
- If a directory matches, everything below it is denied.

### Modes and binary content

- Only regular file modes are allowed: `100644`, `100755` and `100664`. Symlinks (`120000`) and gitlinks (`160000`) are rejected.
- Binary patches (`GIT binary patch`, `Binary files ... differ`, NUL bytes) are rejected.

### Containment

A path is rejected if any existing component is a symlink or junction, or if the resolved path lands outside the root.

### Base hashes

- The base for each file is `PatchOutput.expected_hashes`, or failing that `ContextBundle.file_hashes`.
- The current bytes must match the base.
- If neither source has a hash for a modified file, the check fails.
- New files and rename targets must not already exist.

### Default limits

| Limit | Default |
|---|---|
| Files | 50 |
| Hunks | 500 |
| Changed lines | 5000 |
| Size | 1 MB |

### Overlap

`check_overlap` compares paths case-insensitively, including rename targets.

### Applying a patch

`apply_to_copy` copies the tree into `tempfile.mkdtemp`.

- **Excluded from the copy:** `.git`, `.hg`, `.svn`, `.venv`, `venv`, `node_modules`, caches, all symlinks and all junctions.
- **Before applying:** paths, the deny-list and limits are checked again (defence in depth).
- **Matching:** context must match exactly, with no fuzz. A hunk may move by an offset, and the match nearest the stated line wins. Hunks must apply in order.
- **Files:** CRLF/LF style and `\ No newline at end of file` are preserved. A file that is not UTF-8 makes the apply fail.
- **Safety:** the original tree is only read. The tests hash it before and after.

## Runner and isolation limits (read this)

- **Command source:** the argv comes only from `ValidationProfileSpec`. It is run with `create_subprocess_exec` and no shell.
- **Executable lookup:**
  - A bare name is looked up only in absolute `PATH` entries of the sanitised environment, never in `.` or the cwd.
  - A name containing a separator resolves against the cwd.
  - On Windows, `.bat`/`.cmd` targets are refused because `CreateProcess` would run them through `cmd.exe`.
- **Environment:** only keys in `env_allowlist` are passed (matched case-insensitively on Windows). stdin is `DEVNULL`.
- **Output:** stdout and stderr are merged. Only the last `max_output_bytes` are kept, and at most 3000 characters go into `ValidationCheck.detail`. The validator replaces the copy root path with `<workspace-copy>`.
- **Timeout and cancellation** kill the whole process tree:
  - On Windows: `CREATE_NEW_PROCESS_GROUP`, plus a Job Object with kill-on-close, plus `taskkill /PID <pid> /T /F`.
  - On POSIX: `start_new_session=True` plus `killpg(SIGKILL)`.
- **After a normal exit:** leftover descendants are also killed.
- **Waiting for exit:** the runner polls `returncode`, because `Process.wait()` in Python 3.12+ also waits for pipes to close.
- **Cancellation:** raises `DelegateError(CANCELLED)` after the kill.

**A temporary copy is not a security sandbox.** This is especially true on Windows. Validation commands run repository code with the full rights of the user running the server. That code can read your files, use the network and start processes.

- `allow_network=False` is **not enforced**.
- Profiles run only for workspaces configured with `trusted = true`.
- For untrusted code, use OS isolation such as a VM, a container or Windows Sandbox.

## Residual risks

- **Job Object race:** there is a short window between process creation and assignment to the Job Object. `taskkill /T` covers this case while the parent is still alive.
- **TOCTOU:** files can change between `check_patch` (hash check) and the copy. The copy is what gets tested; the original is never written.
- **Secrets in test output:** test output can contain secrets that the repository's tests print. The output is not redacted beyond the workspace paths.
