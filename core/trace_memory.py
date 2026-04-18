from __future__ import annotations

import json
from pathlib import Path

from core.types import TraceMemory


def load_trace_memory(path: str) -> TraceMemory:
    p = Path(path)
    if not p.exists():
        return TraceMemory()
    data = json.loads(p.read_text(encoding="utf-8"))
    return TraceMemory(
        success_examples=data.get("success_examples", []),
        failure_examples=data.get("failure_examples", []),
    )


def save_trace_memory(path: str, trace: TraceMemory) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(
            {
                "success_examples": trace.success_examples,
                "failure_examples": trace.failure_examples,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
