"""Fake GitHub Copilot CLI (1.0.121) for offline unit tests."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--fake-mode", default=None)
    parser.add_argument("--record", default=None)
    parser.add_argument("-v", "--version", action="store_true")
    parser.add_argument("-p", "--prompt", default=None)
    parser.add_argument("--output-format", default="text")
    parser.add_argument("--no-auto-update", action="store_true")
    parser.add_argument("--no-color", action="store_true")
    parser.add_argument("--model", default="gpt-4.1")
    parser.add_argument("--max-ai-credits", default=None)
    parser.add_argument("--usage-output-file", default=None)
    parser.add_argument("--disable-builtin-mcps", action="store_true")
    parser.add_argument("--sync-session", default=None)
    parser.add_argument("--available-tools", nargs="*", default=[])
    parser.add_argument("--deny-tool", action="append", default=[])
    ns, rest = parser.parse_known_args(argv)

    mode = ns.fake_mode or os.environ.get("FAKE_COPILOT_MODE", "success")
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    if ns.record:
        rec = {
            "pid": os.getpid(),
            "argv": raw_argv,
            "rest": rest,
            "env_keys": sorted(os.environ.keys()),
            "copilot_home": os.environ.get("COPILOT_HOME"),
            "cwd_entries": sorted(p.name for p in Path.cwd().iterdir()),
        }
        Path(ns.record).write_text(json.dumps(rec), encoding="utf-8")

    if ns.version:
        if mode == "version_old":
            print("GitHub Copilot CLI 1.0.100.")
        else:
            print("GitHub Copilot CLI 1.0.121.")
        return 0

    if mode == "hang":
        time.sleep(60.0)
        return 0

    if mode == "auth":
        print(json.dumps({"type": "session.error", "data": {"error": "Authentication required: not logged in."}}))
        print("not logged in; run copilot login", file=sys.stderr)
        return 1

    if mode == "quota":
        print(json.dumps({"type": "session.error", "data": {"error": "Usage limit / quota reached."}}))
        return 1

    if mode == "ratelimit":
        print(json.dumps({"type": "session.error", "data": {"error": "HTTP 429 rate limit exceeded"}}))
        return 1

    if mode == "denied":
        print(
            json.dumps(
                {"type": "tool.denied", "data": {"toolName": "shell", "denied": True, "error": "denied by policy"}}
            )
        )
        print(json.dumps({"type": "result", "data": {"success": True, "deniedTools": ["shell"]}}))
        return 0

    if mode == "malformed":
        print("not-valid-json")
        print("{broken")
        return 0

    # Default: success
    events = [
        {"type": "session.start", "data": {"sessionId": "sess-1", "model": ns.model}},
        {
            "type": "assistant.message",
            "data": {"role": "assistant", "content": json.dumps({"summary": "The answer is 42.", "key_points": ["a"]})},
        },
        {
            "type": "result",
            "data": {
                "success": True,
                "model": ns.model,
                "usage": {"inputTokens": 100, "outputTokens": 20, "totalTokens": 120},
            },
        },
    ]
    for ev in events:
        print(json.dumps(ev))

    if ns.usage_output_file:
        usage_payload = {
            "totalNanoAiu": 1_500_000_000,
            "modelMetrics": {
                ns.model: {
                    "inputTokens": 100,
                    "outputTokens": 20,
                    "cacheReadTokens": 10,
                    "reasoningTokens": 5,
                    "totalTokens": 120,
                }
            },
        }
        Path(ns.usage_output_file).write_text(json.dumps(usage_payload), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
