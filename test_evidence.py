"""Check the claims shipped with this specific research snapshot."""

import json
from pathlib import Path
from statistics import mean, stdev
import unittest


class Evidence(unittest.TestCase):
    def test_public_numbers(self):
        root = Path(__file__).parent
        readme = (root / "README.md").read_text()
        summary = json.loads((root / "docs/summary.json").read_text())
        audit = json.loads((root / "docs/robustness.json").read_text())
        runs = audit["runs"]
        self.assertEqual([r["seed"] for r in runs], [42, 43, 44])
        self.assertIn(f'{audit["common_families"]} 個共同家族', readme)
        for split in ("time", "random"):
            self.assertAlmostEqual(
                runs[0][split]["macro_f1"], summary["bodmas/" + split]["macro_f1"]
            )
        for key in ("macro_f1", "common_macro_f1", "paired_macro_f1"):
            cells = []
            for split in ("random", "time"):
                scores = [r[split][key] for r in runs]
                cells.append(f"{mean(scores):.4f} ± {stdev(scores):.4f}")
            self.assertIn(" | ".join(cells), readme)
        for r in runs:
            self.assertEqual(
                r["time"]["paired_families"], r["random"]["paired_families"]
            )
        for m in summary["months"]:
            self.assertAlmostEqual(float(m["macro_f1"]), runs[0]["monthly"][m["month"]])
        for key, m in summary.items():
            if key != "months":
                self.assertIn(f'{m["accuracy"]:.2%} | {m["macro_f1"]:.4f}', readme)
