"""Generate JSON schemas for wire contracts into ``schemas/``.

uv run python scripts/gen_schemas.py          # write
uv run python scripts/gen_schemas.py --check  # exit 1 if committed schemas are stale
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from multi_agent_delegate.contracts.models import (
    SCHEMA_VERSION,
    BatchRequest,
    BatchResult,
    ContextBundle,
    InferenceRequest,
    InferenceResponse,
    MetricsSummary,
    ModelProfile,
    TaskRequest,
    TaskResult,
    ValidationReport,
)

WIRE_MODELS = {
    "TaskRequest": TaskRequest,
    "TaskResult": TaskResult,
    "BatchRequest": BatchRequest,
    "BatchResult": BatchResult,
    "InferenceRequest": InferenceRequest,
    "InferenceResponse": InferenceResponse,
    "ContextBundle": ContextBundle,
    "ValidationReport": ValidationReport,
    "ModelProfile": ModelProfile,
    "MetricsSummary": MetricsSummary,
}

OUT = Path(__file__).resolve().parent.parent / "schemas"


def render() -> dict[str, str]:
    out = {}
    for name, model in WIRE_MODELS.items():
        schema = model.model_json_schema(mode="serialization")
        schema["$comment"] = f"multi_agent_delegate schema_version {SCHEMA_VERSION}"
        out[f"{name}.schema.json"] = json.dumps(schema, indent=2, sort_keys=True) + "\n"
    return out


def main(argv: list[str]) -> int:
    rendered = render()
    if "--check" in argv:
        stale = [n for n, text in rendered.items() if not (OUT / n).exists() or (OUT / n).read_text("utf-8") != text]
        if stale:
            print("stale schemas: " + ", ".join(stale), file=sys.stderr)
            return 1
        return 0
    OUT.mkdir(exist_ok=True)
    for n, text in rendered.items():
        (OUT / n).write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {len(rendered)} schemas to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
