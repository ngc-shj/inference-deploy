"""Summarise quality (pass rate) and speed (server timings, or wall-clock for vLLM) per run.

Usage: python3 eval/analyze.py results-bench/<label>.jsonl [...]
"""

from __future__ import annotations

import json
import statistics
import sys
from collections.abc import Mapping
from pathlib import Path


def summarise(path: Path) -> dict[str, float | int | str]:
    rows: list[Mapping] = [json.loads(line) for line in path.open()]
    timed = [r["timings"] for r in rows if r.get("timings")]
    gen_tokens = sum(t.get("predicted_n", 0) for t in timed)
    gen_ms = sum(t.get("predicted_ms", 0.0) for t in timed)
    prompt_tokens = sum(t.get("prompt_n", 0) for t in timed)
    prompt_ms = sum(t.get("prompt_ms", 0.0) for t in timed)
    passed = sum(bool(r["passed"]) for r in rows)
    total_s = (gen_ms + prompt_ms) / 1000
    return {
        "label": path.stem,
        "items": len(rows),
        "passed": passed,
        "pass_rate": round(passed / len(rows), 3),
        "empty_replies": sum(1 for r in rows if not r["reply"].strip()),
        "decode_tok_s": round(gen_tokens / (gen_ms / 1000), 1) if gen_ms else None,
        "median_item_decode_tok_s": round(
            statistics.median(t["predicted_per_second"] for t in timed), 1
        ) if timed else None,
        "prefill_tok_s": round(prompt_tokens / (prompt_ms / 1000), 1) if prompt_ms else None,
        "wall_s": round(total_s),
        "s_per_pass": round(total_s / passed) if passed else None,
    }


def main() -> None:
    for arg in sys.argv[1:]:
        print(json.dumps(summarise(Path(arg)), ensure_ascii=False))


if __name__ == "__main__":
    main()
