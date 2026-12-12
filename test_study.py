from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from study import dedup, evaluate
from vision import byte_image


class Checks(unittest.TestCase):
    def test_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "example.bytes"
            path.write_text("00401000 00 ?? FF 80\n")
            self.assertEqual(byte_image(path).tobytes()[:4], bytes([0, 0, 255, 128]))

    def test_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = pd.DataFrame(dict(digest=list("aabb"), family=list("xxxy")))
            self.assertEqual(dedup(d, Path(tmp)).index.tolist(), [0])

    def test_months(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            d = pd.DataFrame(
                dict(
                    month=["a"] * 21 + ["b"] * 20,
                    family=list("x" * 10 + "y" * 10 + "z" + "x" * 10 + "y" * 9 + "z"),
                )
            )
            evaluate(path, d, ["y"] * len(d), ["x", "y"], True)
            tab = pd.read_csv(path / "monthly.csv")
            self.assertEqual(tab.fixed_families.tolist(), [1, 1])
            self.assertEqual(tab.unseen.tolist(), [1, 1])
            self.assertEqual(tab.macro_f1.tolist(), [0, 0])
            evaluate(path, d, ["x"] * len(d), ["x"], True)
            self.assertTrue(pd.read_csv(path / "monthly.csv").macro_f1.eq(1).all())

    def test_results(self):
        root = Path("results")
        if not (root / "bodmas/splits.csv").exists():
            self.skipTest("requires experiment output")
        b = pd.read_csv(root / "bodmas/splits.csv")
        self.assertTrue(b.digest.is_unique)
        self.assertTrue(b.time.value_counts().equals(b.random.value_counts()))
        self.assertLess(
            b[b.time == "train"].month.max(), b[b.time == "val"].month.min()
        )
        self.assertLess(b[b.time == "val"].month.max(), b[b.time == "test"].month.min())
        for task in ("bodmas", "malimg", "synthetic"):
            d = pd.read_csv(root / task / "splits.csv")
            self.assertTrue(d.digest.is_unique)
            files = list((root / task).glob("*/predictions.csv"))
            self.assertEqual(len(files), dict(bodmas=2, malimg=3, synthetic=6)[task])
            for file in files:
                p = pd.read_csv(file)
                col = file.parent.name if task == "bodmas" else "split"
                self.assertEqual(set(p.digest), set(d[d[col] == "test"].digest))
                self.assertEqual(
                    pd.read_csv(
                        file.parent / "confusion.csv", index_col=0
                    ).values.sum(),
                    len(p),
                )
                self.assertTrue(set(p.prediction) <= set(d[d[col] == "train"].family))
