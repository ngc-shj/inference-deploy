"""Public-benchmark subsets: LiveCodeBench (stdin problems) and MMLU-Pro.

Sampling is seeded, so every model sees the same problems.

Usage:
    python3 eval/bench.py --base-url http://127.0.0.1:8080 --model NAME \
        --label qwen4-q6-mtp --data-dir ~/eval-data --out eval/results-bench
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import re
import subprocess
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path

from run_quality import chat, extract_code

LCB_SAMPLE = 40
MMLU_SAMPLE = 150
RUN_TIMEOUT = 10
LETTER = re.compile(r"\b([A-J])\b")


@dataclasses.dataclass(frozen=True)
class Item:
    bench: str
    item_id: str
    passed: bool
    reply: str
    timings: Mapping


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as fh:
        return [json.loads(line) for line in fh]


def lcb_stdin_tests(row: Mapping) -> list[dict]:
    tests = json.loads(row["public_test_cases"])
    return tests if tests and all(t["testtype"] == "stdin" for t in tests) else []


def run_lcb(row: Mapping, reply: str) -> bool:
    program = extract_code(reply)
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "solution.py"
        script.write_text(program)
        for test in lcb_stdin_tests(row):
            try:
                proc = subprocess.run(
                    ["python3", "-I", str(script)],
                    input=test["input"],
                    capture_output=True,
                    text=True,
                    timeout=RUN_TIMEOUT,
                    cwd=tmp,
                )
            except subprocess.TimeoutExpired:
                return False
            if proc.returncode != 0 or proc.stdout.split() != test["output"].split():
                return False
    return True


def lcb_prompt(row: Mapping) -> str:
    return (
        f"{row['question_content']}\n\n"
        "Write a Python program that reads from standard input and writes to standard output. "
        "Return only one Python code block."
    )


def mmlu_prompt(row: Mapping) -> str:
    letters = "ABCDEFGHIJ"
    options = "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(row["options"]))
    return (
        f"{row['question']}\n\n{options}\n\n"
        "Answer with the letter of the correct option only."
    )


def mmlu_correct(row: Mapping, reply: str) -> bool:
    found = LETTER.findall(reply.strip())
    return bool(found) and found[-1] == row["answer"]


def timed_chat(args: argparse.Namespace, prompt: str, thinking: bool) -> tuple[Mapping, Mapping]:
    """Return the reply and its timings. Servers without llama.cpp `timings` (vLLM)
    get decode figures from `usage` over the request's wall time, prefill included."""
    start = time.monotonic()
    reply = chat(args.base_url, args.model, prompt, thinking, args.max_tokens, args.reasoning_effort)
    if "timings" in reply:
        return reply, reply["timings"]
    elapsed_ms = (time.monotonic() - start) * 1000
    usage = reply.get("usage", {})
    tokens = usage.get("completion_tokens", 0)
    return reply, {
        "prompt_n": usage.get("prompt_tokens", 0),
        "predicted_n": tokens,
        "predicted_ms": elapsed_ms,
        "predicted_per_second": tokens / (elapsed_ms / 1000),
        "wall_clock": True,
    }


def run_all(args: argparse.Namespace) -> list[Item]:
    data = Path(args.data_dir).expanduser()
    thinking = args.thinking == "on"
    items: list[Item] = []

    lcb_rows = load_jsonl(data / "lcb-stdin.jsonl")
    lcb_rows = random.Random(0).sample(lcb_rows, LCB_SAMPLE)
    for row in lcb_rows:
        reply, timings = timed_chat(args, lcb_prompt(row), thinking)
        content = reply["choices"][0]["message"].get("content") or ""
        passed = run_lcb(row, content)
        items.append(Item("lcb", row["question_id"], passed, content, timings))
        print(f"lcb  {row['question_id'][:24]:<24} {'PASS' if passed else 'FAIL'}", flush=True)

    mmlu_rows = random.Random(0).sample(load_jsonl(data / "mmlu-pro.jsonl"), MMLU_SAMPLE) if not args.lcb_only else []
    for row in mmlu_rows:
        reply, timings = timed_chat(args, mmlu_prompt(row), thinking)
        content = reply["choices"][0]["message"].get("content") or ""
        passed = mmlu_correct(row, content)
        items.append(Item("mmlu", str(row["question_id"]), passed, content, timings))
    if not args.lcb_only:
        print(f"mmlu done: {sum(i.passed for i in items if i.bench == 'mmlu')}/{MMLU_SAMPLE}", flush=True)
    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--thinking", choices=["on", "off"], default="off")
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high"])
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--lcb-only", action="store_true")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", type=Path, default=Path("eval/results-bench"))
    args = parser.parse_args()

    items = run_all(args)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.label}.jsonl"
    with path.open("w") as fh:
        for item in items:
            fh.write(json.dumps(dataclasses.asdict(item), ensure_ascii=False) + "\n")

    for bench in ("lcb", "mmlu"):
        subset = [i for i in items if i.bench == bench]
        print(f"{args.label} {bench}: {sum(i.passed for i in subset)}/{len(subset)}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
