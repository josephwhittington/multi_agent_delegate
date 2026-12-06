# Context builder (W2): workspace and context security

`multi_agent_delegate.context.WorkspaceContextBuilder(config: AppConfig, estimator: TokenEstimator | None = None, *, max_hash_bytes=256 MiB)`
implements `contracts.ContextBuilder`. It turns `TaskRequest.relative_paths` into a bounded,
line-numbered `ContextBundle` with evidence and hashes. It imports only `multi_agent_delegate.contracts`.

## Workspace registry (`paths.WorkspaceRegistry`)
Built at construction from `config.workspaces`. Each root is canonicalised with
`os.path.realpath(strict=True)`. The constructor raises `INVALID_INPUT` for a duplicate id, a root
that is empty, relative or drive-less (`\x`), UNC (`\\server\share`), a device path (`\\?\`, `\\.\`),
missing, not a directory, or resolving to UNC (this includes mapped network drives), and for
identical roots. One root may sit inside another only when the outer workspace is local-only
(`allow_remote = false`); a remote-approved workspace may not contain any other workspace, so a
local-only tree can never be sent out through it. Requests name a workspace by id and every policy
check uses that workspace's settings, so a nested file can be reached through either id with that
id's rules. An unknown `workspace_id` at request time is `ACCESS_DENIED`.

## Request processing
**Phase 1: authorize. No file is opened in this phase.** Every requested path is checked:
1. `normalize_relative_path`: `\` becomes `/`, and `.` and empty components are dropped. `ACCESS_DENIED`
   for: NUL; a leading `/` or `\` (absolute, UNC, device); a drive letter; a `..` component; a `:` in
   any component (ADS, drive); `<>"|?*` or control characters; a trailing dot or space; Windows
   reserved names (`CON PRN AUX NUL COM0-9 LPT0-9 COM¹²³ LPT¹²³ CONIN$ CONOUT$ CLOCK$`, with or
   without an extension); more than 1024 characters. Empty or root-only paths are `INVALID_INPUT`.
2. Secret patterns, then deny patterns, are matched against the requested name. A match puts the path
   in `omitted_items` (`secret` or `denied`) and the file is **not read**. A missing secret file is
   still reported as `secret`, so the result does not reveal whether it exists.
3. `resolve_path` calls `lstat` on each component in turn. If any component is a symlink, a junction
   (`os.path.isjunction`) or any reparse point (`FILE_ATTRIBUTE_REPARSE_POINT` or `st_reparse_tag`),
   the request gets `ACCESS_DENIED`, unless the workspace sets `follow_symlinks`. In every case
   `realpath` must stay inside the root (`os.path.commonpath` on `normcase`d paths), and the root itself
   is rejected. A directory is `INVALID_INPUT` (only files are accepted). Anything that is not a regular
   file is `ACCESS_DENIED`. A missing path becomes a `missing` omission.
4. Secret and deny patterns are matched again, this time against the **canonical on-disk** relative
   path. This catches links to secrets, 8.3 short-name aliases and case variants.
5. Aliases of the same file (same `st_dev`/`st_ino`) are included once. Each later alias is reported
   as `ignored` with the detail `same file as '...'` (see the contract proposal below).

Any `ACCESS_DENIED` aborts the whole request. A single hostile path therefore means no content at
all is read (T05).

**Phase 2: read**, in sorted order of normalised path:
- **`.gitignore`**: the root's `.gitignore` and the one in each ancestor directory are read through the
  same safe path. A `.gitignore` that is a link or is larger than 1 MiB is skipped. The supported
  syntax is comments, `!`, escapes, trailing `/`, anchoring, `*`, `?`, `[...]` and `**`. Deeper files
  win, and within one file the last matching rule wins. A file under an ignored directory stays
  ignored. Matches become `ignored` omissions. Ignore rules can only remove files: `!.env` never makes
  a secret readable. `.git/info/exclude` and global excludes are not read. On Windows, matching is
  case-insensitive.
- **Oversize**: files larger than `max_hash_bytes` become `oversize` and are not opened.
- **Safe open** (`safeio.read_checked`): `lstat` (phase 1), then `open`, then `fstat`. If
  `(st_dev, st_ino, st_size)` or the file type differs, the result is `ACCESS_DENIED`. Where
  available, `O_NOFOLLOW`, `O_NOINHERIT` and `O_BINARY` are set. The whole file is streamed so that
  `content_sha256` and `total_lines` describe the **full file**, but only the first
  `min(max_file_bytes, max_total_bytes - used)` bytes are kept. A file that shrinks during the read
  gets `ACCESS_DENIED`. After the read, the path is resolved again and must give the same
  `(st_dev, st_ino)`.
- **Binary**: a NUL byte in the first 8 KiB, or text that is not valid UTF-8, gives `binary`. A leading
  BOM is dropped.
- **Truncation**: a truncated prefix is cut back to the last complete line, or to the last complete
  UTF-8 character if it holds only one line. The file is still included, with an extra `truncated`
  omission such as `included lines 1-N of M; byte cap of C reached`.
- **Token budget**: if a whole file does not fit, the largest prefix of lines that fits is included
  (again with a `truncated` omission). If no line fits, the file gets a `budget` omission. If nothing
  fits at all, the result is `CONTEXT_OVERFLOW`. An empty request, or one where every file is
  secret, gives an empty bundle. Once `max_total_bytes` is used up, the remaining files are `budget`.

## Output format
```
<<<FILE path="src/app.py" lines=1-2 of=2 sha256=<full-file sha256>[ truncated=true]>>>
1| def add(a, b):
2|     return a + b
<<<END FILE path="src/app.py">>>
```
File text is untrusted data and is never interpreted. Every content line starts with `<n>| `, so a
file cannot forge a header. Characters that tokenizers may treat as line breaks (`\r`, `\v`, `\f`,
`\x1c-\x1e`, `\x85`, ` `, ` `) are shown as `\uXXXX`. Line numbers count `\n`, and a CRLF
`\r` is dropped.

Each included file contributes one `Evidence(path, 1, k, sha256-of-full-file)`. An empty file has no
evidence. `file_hashes` covers the included files. `estimated_tokens` is the estimate of the final
`content` and is always `<= budget_tokens`. Omissions are sorted by path. Building twice from the
same inputs gives an identical bundle.

## Tokens, chunking, redaction
- `tokens.TokenEstimator` is a protocol with `estimate(text) -> int`. The default `CharRatioEstimator`
  computes `ceil(chars/3)`, which is conservative and sub-additive.
- `chunking.iter_chunks(text, *, path, content_sha256, chunk_tokens, estimator, total_lines)` yields
  `Chunk(path, start_line, end_line, text, estimated_tokens, content_sha256, partial)`. The chunks are
  deterministic, cover every line exactly once, and are each `<= chunk_tokens`. A line that is too long
  is split into `partial` chunks that share its line number.
  `WorkspaceContextBuilder.chunk_file(workspace_id, relative_path, chunk_tokens, *, max_bytes=None)` /
  `chunk_file_sync` applies the same policy and returns `ChunkedFile(path, chunks, content_sha256,
  total_lines, omitted)` (this is Flow B).
- `redaction.redact(text) -> (text, count)` replaces private key blocks (including unterminated ones),
  JWTs, AWS access key ids, GitHub, GitLab and Slack tokens, Slack webhooks, Bearer/Token/Basic
  credentials, `password=`/`secret=`/`api_key=`/`token=`-style assignments (also JSON and ADO
  `Password=...;`) and connection-string passwords with `[REDACTED:<kind>]`. Use it on log-analysis
  output and metrics. It is best-effort defence in depth: secret files are never read in the first
  place.

## Residual risks (documented, not solved)
- **TOCTOU between the walk and `open`.** Windows has no `openat`/`O_NOFOLLOW` in Python. Suppose an
  attacker with write access to the workspace swaps a parent directory for a junction after the
  `lstat` walk. The OS can then open a file outside the root. That content is never returned: the
  `fstat` identity check and the re-resolution after the read reject it (tested). However, the
  outside file *was opened* and read into memory, and a swap that is undone between the read and the
  re-check is not detected. The defence is to not grant untrusted parties write access to configured
  workspaces.
- **Hard links** to files outside the root cannot be told apart from ordinary files. They are read.
- **Actively written files** (growing logs) can fail the size identity check (`ACCESS_DENIED`).
  Snapshot such logs before delegating them.
- Reparse points other than symlinks and junctions (OneDrive placeholders, dedup, AppExecLinks) are
  treated as links, so they are denied unless `follow_symlinks` is set. Roots on mapped network drives
  are rejected because they resolve to UNC.
- Secret and deny matching uses case-folded `fnmatch` on all platforms and deliberately over-matches
  (for example, `*secret*` also hits `secret_manager.py`). Gitignore support is a subset of git's.
- Redaction is pattern-based: credentials in an unknown format may survive it.
- A file is hashed in full even when only a prefix is returned. `max_hash_bytes` bounds this cost.
