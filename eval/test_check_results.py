"""Run: python3 -m unittest discover -s eval -p 'test_*.py'"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))

from check_results import format_p, sign_test  # noqa: E402


def run_checker(readme: Path) -> list[str]:
    out = subprocess.run(
        [sys.executable, str(EVAL_DIR / "check_results.py"), str(readme)],
        capture_output=True, text=True, check=True,
    )
    return out.stdout.splitlines()


class CheckResultsTest(unittest.TestCase):
    def test_committed_readme_has_no_mismatches(self):
        self.assertEqual(run_checker(EVAL_DIR / "README.md")[-1], "0")

    def test_edited_results_cell_is_counted(self):
        text = (EVAL_DIR / "README.md").read_text().replace("| 135.8 |", "| 135.9 |", 1)
        self.assertNotEqual(text, (EVAL_DIR / "README.md").read_text())
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "README.md"
            path.write_text(text)
            self.assertEqual(run_checker(path)[-1], "1")

    def test_edited_sign_test_cell_is_counted(self):
        text = (EVAL_DIR / "README.md").read_text().replace("| Qwen4 z1mn | 2 |", "| Qwen4 z1mn | 3 |", 1)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "README.md"
            path.write_text(text)
            self.assertEqual(run_checker(path)[-1], "1")

    def test_format_p_matches_readme_style(self):
        self.assertEqual(format_p(2 * 0.5**7), "p ≈ 0.02")
        self.assertEqual(format_p(2 * 0.5**8), "p ≈ 0.008")
        self.assertEqual(format_p(1e-5), "p < 0.001")

    def test_sign_test_counts_discordant_items(self):
        bench = EVAL_DIR / "results-bench"
        base = bench / "inkling2-mini-q4kxl-dspark-ul9c-think-on-lcb32k.jsonl"
        only_other, only_base, _ = sign_test(base, base)
        self.assertEqual((only_other, only_base), (0, 0))


if __name__ == "__main__":
    unittest.main()
