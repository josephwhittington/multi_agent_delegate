"""Offline stand-in for the ``agy`` CLI (version-labelled replays of real 1.5.25 output).

Invoked as ``python fake_agy.py [--scenario NAME] [--record PATH] [--response PATH] <agy args...>``.
The leading options are consumed here (the adapter's test seam puts them in its argv prefix);
everything after them is what the adapter passed to "agy".
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIX = HERE / "1.5.25"
MODELS = [
    ("gemini-4-neon-high", "Gemini 4 Neon (High)"),
    ("gemini-4-hydrogen-low", "Gemini 4 Hydrogen (Low)"),
    ("gemini-4-hydrogen-medium", "Gemini 4 Hydrogen (Medium)"),
    ("claude-opus-5-5-high", "Claude Opus 5.5 (High)"),
]


def emit(stdout: str, stderr: str = "", code: int = 0) -> None:
    sys.stdout.write(stdout)
    sys.stdout.flush()
    sys.stderr.write(stderr)
    sys.stderr.flush()
    sys.exit(code)


def fixture(name: str) -> None:
    d = json.loads((FIX / f"{name}.json").read_text(encoding="utf-8"))
    emit(d["stdout"], d["stderr"], d["exit_code"])


def ev(kind: str, payload: dict[str, object]) -> str:
    return json.dumps({"event": kind, kind: payload}) + "\n"


def stream(
    response: str,
    *,
    mode: str = "strict",
    status: str = "SUCCESS",
    extra: dict[str, object] | None = None,
    steps: str = "",
    usage: dict[str, int] | None = None,
) -> str:
    res: dict[str, object] = {
        "conversation_id": "c-1",
        "status": status,
        "response": response,
        "duration_seconds": 1.5,
        "num_turns": 1,
        "usage": usage
        or {
            "input_tokens": 1200,
            "output_tokens": 80,
            "thinking_tokens": 30,
            "cache_read_tokens": 400,
            "total_tokens": 1280,
        },
    }
    res.update(extra or {})
    return (
        ev("init", {"model": "m", "cwd": ".", "tools": ["view_file"], "permission_mode": mode})
        + steps
        + ev("result", res)
    )


def main() -> None:
    args = sys.argv[1:]
    scenario, record, response_file = "success", None, None
    while args and args[0] in ("--scenario", "--record", "--response"):
        flag, value, args = args[0], args[1], args[2:]
        if flag == "--scenario":
            scenario = value
        elif flag == "--record":
            record = value
        else:
            response_file = value

    if args == ["--version"]:
        emit("1.4.9\n" if scenario == "old_version" else "1.5.25\n")
    if args[:1] == ["models"]:
        emit("".join(f"{a}\t{b}\n" for a, b in MODELS), "Fetching available models...\n")
    if args[:1] == ["usage"]:
        if scenario == "usage_auth":
            emit("", "error: authentication required: run agy to sign in\n", 1)
        if scenario == "usage_garbage":
            emit("not json\n")
        d = json.loads((FIX / "usage_full.json").read_text(encoding="utf-8"))
        data = json.loads(d["stdout"])
        if scenario in ("quota_zero", "quota_zero_5h"):
            for g in data["command"]["data"]["groups"]:
                for b in g["buckets"]:
                    if b["id"] == "gemini-5h":
                        b["remaining_fraction"] = 0
        emit(json.dumps(data) + "\n")

    # ---- a print-mode run
    stdin = sys.stdin.buffer.read()
    if record:
        settings = None
        if "--settings" in args:
            settings = json.loads(Path(args[args.index("--settings") + 1]).read_text(encoding="utf-8"))
        schema = None
        if "--json-schema" in args:
            schema = json.loads(Path(args[args.index("--json-schema") + 1]).read_text(encoding="utf-8"))
        Path(record).write_text(
            json.dumps(
                {
                    "argv": args,
                    "stdin": stdin.decode("utf-8"),
                    "env_keys": sorted(os.environ),
                    "cwd_entries": sorted(os.listdir(".")),
                    "settings": settings,
                    "schema": schema,
                    "pid": os.getpid(),
                }
            ),
            encoding="utf-8",
        )
    if scenario == "success":
        text = Path(response_file).read_text(encoding="utf-8") if response_file else "ANSWER"
        emit(stream(text))
    if scenario == "structured":
        emit(stream("ignored prose", extra={"structured_output": {"summary": "S", "key_points": ["a"]}}))
    if scenario == "hang":
        time.sleep(600)
    if scenario == "flood":
        while True:
            sys.stdout.write("x" * 65536)
    if scenario == "auth":
        emit(
            stream("", status="ERROR", extra={"error": "authentication required"}),
            "error: authentication required\n",
            1,
        )
    if scenario == "quota":
        block = json.dumps({"short_error": "5-hour usage limit reached", "status": "RESOURCE_EXHAUSTED"})
        emit(stream("", status="ERROR", extra={"error": "5-hour usage limit reached"}), f"AGY_ERROR: {block}\n", 3)
    if scenario == "rate":
        emit(stream("", status="ERROR", extra={"error": "HTTP 429 Too Many Requests"}), "", 3)
    if scenario == "slow_rate":
        time.sleep(1.0)
        emit(stream("", status="ERROR", extra={"error": "HTTP 429 Too Many Requests"}), "", 3)
    if scenario == "credits":
        emit(stream("", status="ERROR", extra={"error": "Quota reached. Turn on AI credits to continue."}), "", 3)
    if scenario == "cancelled":
        emit(stream("partial", status="CANCELED"), "", 130)
    if scenario == "waiting":
        emit(stream("partial", status="WAITING"), "", 0)
    if scenario == "multi_result":
        emit(stream("A") + ev("result", {"status": "SUCCESS", "response": "B"}))
    if scenario == "no_result":
        emit(ev("init", {"permission_mode": "strict"}))
    if scenario == "unknown_events":
        emit(ev("telemetry", {"x": 1}) + "garbage line\n" + stream("OK"))
    if scenario == "denied_empty":
        step = ev("step_update", {"step_type": "tool", "state": "ERROR", "tool_name": "run_command"})
        emit(stream("", steps=step, extra={"denied_actions": [{"action": "command"}]}))
    if scenario == "exit0_error_status":
        emit(stream("looks fine", status="ERROR", extra={"error": "internal"}), "", 0)
    if scenario == "nonzero_success":
        emit(stream("looks fine"), "", 2)
    if scenario.startswith("fixture:"):
        fixture(scenario.split(":", 1)[1])
    emit("", f"unknown scenario {scenario}\n", 64)


if __name__ == "__main__":
    main()
