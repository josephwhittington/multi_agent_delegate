"""Print a compact summary of a finished job and save its diff, without loading it into a chat.

Usage: python scripts/job_result.py <job_id> [diff_out_path]
Prints status, model, error, the output kind/summary/warnings and the diff size; writes the
proposed diff (if any) to diff_out_path (default: <job_id>.diff in the current directory).
"""

import json
import os
import sqlite3
import sys

DB = os.path.expandvars(r"%LOCALAPPDATA%\multi_agent_delegate\multi_agent_delegate.sqlite")


def _find_diff(node: object) -> str | None:
    if isinstance(node, dict):
        for key in ("diff", "patch", "unified_diff"):
            val = node.get(key)
            if isinstance(val, str) and val.strip():
                return val
        for val in node.values():
            found = _find_diff(val)
            if found:
                return found
    elif isinstance(node, list):
        for val in node:
            found = _find_diff(val)
            if found:
                return found
    return None


def main() -> None:
    job_id = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else f"{job_id}.diff"
    con = sqlite3.connect(DB)
    row = con.execute(
        "select status, model_id, attempts, error_code, result_json from jobs where job_id = ?", (job_id,)
    ).fetchone()
    if row is None:
        sys.exit(f"no job {job_id}")
    status, model, attempts, error_code, raw = row
    print(f"{job_id}: status={status} model={model} attempts={attempts} error={error_code}")
    res = json.loads(raw) if raw else {}
    if res.get("error"):
        print("error:", json.dumps(res["error"])[:600])
    output = res.get("output") or {}
    print("output keys:", sorted(output))
    for key in ("summary", "explanation", "notes", "open_questions"):
        if output.get(key):
            print(f"{key}:", str(output[key])[:1200])
    for w in res.get("warnings", [])[:8]:
        print("warning:", str(w)[:300])
    for v in res.get("validation", [])[:4]:
        failed = [c for c in v.get("checks", []) if not c.get("passed")]
        print(
            "validation passed:",
            v.get("passed"),
            "failed checks:",
            [(c["name"], c.get("detail", "")[:200]) for c in failed],
        )
    usage = res.get("usage") or {}
    print("usage:", {k: usage.get(k) for k in ("input_tokens", "output_tokens", "total_tokens")})
    diff = _find_diff(output)
    if diff:
        with open(out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(diff if diff.endswith("\n") else diff + "\n")
        files = [ln[6:] for ln in diff.splitlines() if ln.startswith("+++ b/")]
        print(f"diff: {len(diff)} chars, files={files} -> {out}")
    else:
        print("diff: none")


if __name__ == "__main__":
    main()
