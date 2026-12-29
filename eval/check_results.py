"""Recompute the results tables in eval/README.md from results-bench/ and report the rows that disagree.

Usage: python3 eval/check_results.py [README.md]

eval/runs.json maps each table row to a results-bench label. The last line of
output is the number of mismatched rows (0 when README and raw data agree).
"""

from __future__ import annotations

import json
import re
import sys
from math import comb
from pathlib import Path

from analyze import summarise

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_HEADER = "| Box | Model | Server | Pass |"
SIGN_HEADER = "| Against Inkling"


def table_rows(lines: list[str], header_prefix: str) -> list[list[str]]:
    """Cells of each body row of the table whose header line starts with header_prefix."""
    start = next((i for i, line in enumerate(lines) if line.startswith(header_prefix)), None)
    if start is None:
        return []
    rows = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip().strip("|").split(" | ")])
    return rows


def number(cell: str) -> float | None:
    text = re.sub(r"[*†‡,\s]", "", cell)
    return None if text in ("", "—") else float(text)


def format_p(p: float) -> str:
    if p < 0.001:
        return "p < 0.001"
    return f"p ≈ {p:.3f}" if p < 0.01 else f"p ≈ {p:.2f}"


def sign_test(baseline: Path, other: Path) -> tuple[int, int, float]:
    def passed(path: Path) -> dict[str, bool]:
        return {r["item_id"]: bool(r["passed"]) for r in map(json.loads, path.open())}

    base, oth = passed(baseline), passed(other)
    only_other = sum(oth[i] and not base[i] for i in base.keys() & oth.keys())
    only_base = sum(base[i] and not oth[i] for i in base.keys() & oth.keys())
    n = only_other + only_base
    tail = sum(comb(n, k) for k in range(min(only_other, only_base) + 1)) / 2**n if n else 1.0
    return only_other, only_base, min(1.0, 2 * tail)


def check_result_row(cells: list[str], run: dict, bench: Path) -> list[str]:
    s = summarise(bench / f"{run['label']}.jsonl")
    decode = s["median_item_decode_tok_s"] if run.get("decode") == "median" else s["decode_tok_s"]
    expected = {
        "Pass": f"{s['passed']}/{s['items']}",
        "Empty": s["empty_replies"],
        "Decode": decode,
        "Prefill": None if s["prefill_tok_s"] is None else int(s["prefill_tok_s"] + 0.5),
        "Wall": s["wall_s"],
        "s/pass": s["s_per_pass"],
    }
    shown = {
        "Pass": re.sub(r"[*\s]", "", cells[3]),
        "Empty": number(cells[4]),
        "Decode": number(cells[5]),
        "Prefill": number(cells[6]),
        "Wall": number(cells[7]),
        "s/pass": number(cells[8]),
    }
    return [
        f"{name}: README {shown[name]} != recomputed {want}"
        for name, want in expected.items()
        if shown[name] != want
    ]


def main() -> None:
    readme = Path(sys.argv[1]) if len(sys.argv) > 1 else EVAL_DIR / "README.md"
    runs = json.loads((EVAL_DIR / "runs.json").read_text())
    bench = EVAL_DIR / "results-bench"
    lines = readme.read_text().splitlines()
    mismatches = 0

    results = table_rows(lines, RESULTS_HEADER)
    for run in runs["results"]:
        row = next(
            (c for c in results
             if c[0] == run["box"] and c[1].replace("**", "").startswith(run["model"])),
            None,
        )
        problems = (
            ["row missing from README"] if row is None else check_result_row(row, run, bench)
        )
        if problems:
            mismatches += 1
            print(f"results row {run['box']} / {run['model']}: " + "; ".join(problems))
    mapped = len(runs["results"])
    if len(results) != mapped:
        mismatches += abs(len(results) - mapped)
        print(f"results table has {len(results)} rows, runs.json maps {mapped}")

    signs = table_rows(lines, SIGN_HEADER)
    for name, label in runs["sign_test"].items():
        row = next((c for c in signs if c[0] == name), None)
        if row is None:
            mismatches += 1
            print(f"sign test row {name}: row missing from README")
            continue
        only_other, only_base, p = sign_test(bench / f"{runs['baseline']}.jsonl", bench / f"{label}.jsonl")
        want = [str(only_other), str(only_base), format_p(p)]
        if row[1:4] != want:
            mismatches += 1
            print(f"sign test row {name}: README {row[1:4]} != recomputed {want}")
    if len(signs) != len(runs["sign_test"]):
        mismatches += abs(len(signs) - len(runs["sign_test"]))
        print(f"sign test table has {len(signs)} rows, runs.json maps {len(runs['sign_test'])}")

    print(mismatches)


if __name__ == "__main__":
    main()
