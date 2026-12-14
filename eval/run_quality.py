"""Run the quality tasks against an OpenAI-compatible server and score them.

Usage:
    python3 eval/run_quality.py --base-url http://127.0.0.1:8080 \
        --model NAME --label qwen4-q6-mtp --thinking off --out eval/results
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import subprocess
import tempfile
import urllib.request
from collections.abc import Mapping
from pathlib import Path

from tasks import CODING, JAPANESE

CODE_BLOCK = re.compile(r"```(?:python)?\n(.*?)```", re.DOTALL)
REQUEST_TIMEOUT = 3600


@dataclasses.dataclass(frozen=True)
class Result:
    task_id: str
    passed: bool
    content: str
    reasoning: str
    detail: str


def chat(
    base_url: str,
    model: str,
    prompt: str,
    thinking: bool,
    max_tokens: int,
    reasoning_effort: str | None,
) -> Mapping:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
        return json.load(resp)


def extract_code(content: str) -> str:
    match = CODE_BLOCK.search(content)
    return match.group(1) if match else content


def run_coding(task: Mapping, content: str) -> tuple[bool, str]:
    solution = extract_code(content)
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "check.py"
        script.write_text(solution + "\n\n" + task["tests"])
        try:
            proc = subprocess.run(
                ["python3", "-I", str(script)],
                capture_output=True,
                text=True,
                timeout=20,
                cwd=tmp,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
    if proc.returncode == 0:
        return True, "ok"
    return False, (proc.stderr.strip().splitlines() or ["failed"])[-1]


def evaluate(args: argparse.Namespace) -> list[Result]:
    results: list[Result] = []
    thinking = args.thinking == "on"
    for task in CODING + JAPANESE:
        reply = chat(
            args.base_url,
            args.model,
            task["prompt"],
            thinking,
            args.max_tokens,
            args.reasoning_effort,
        )
        message = reply["choices"][0]["message"]
        content = message.get("content") or ""
        reasoning = message.get("reasoning_content") or ""
        if "tests" in task:
            passed, detail = run_coding(task, content)
        else:
            passed, detail = bool(task["check"](content.strip())), "check"
        results.append(Result(task["id"], passed, content, reasoning, detail))
        print(f"{task['id']:<24} {'PASS' if passed else 'FAIL'}  {detail}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--thinking", choices=["on", "off"], required=True)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high"])
    parser.add_argument("--out", type=Path, default=Path("eval/results"))
    args = parser.parse_args()

    results = evaluate(args)
    passed = sum(r.passed for r in results)
    print(f"\n{args.label} thinking={args.thinking}: {passed}/{len(results)} passed")

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.label}-thinking-{args.thinking}.jsonl"
    with path.open("w") as fh:
        for r in results:
            fh.write(json.dumps(dataclasses.asdict(r), ensure_ascii=False) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
