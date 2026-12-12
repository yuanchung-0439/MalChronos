"""Offline regression tests. No external samples or downloaded weights."""

from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from audit import audit_run
from study import chronological, evaluate, main
from vision import architecture, byte_image, explain, focal
from PIL import Image


class Pipeline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "run"

    def test_utc_order(self):
        d = pd.DataFrame(
            {"timestamp": ["2020-06-30T23:00:00Z", "2020-07-01T01:00:00+08:00"]}
        )
        ordered = chronological(d)
        self.assertEqual(ordered.index.tolist(), [1, 0])
        self.assertEqual(ordered.month.tolist(), ["2020-06", "2020-06"])

    def test_invalid_dates_and_flags(self):
        for args in (
            ["--val", "2020-7"],
            ["--test", "2020-04"],
            ["--epochs", "0"],
            ["--lr", "nan"],
            ["--batch", "0"],
        ):
            with self.subTest(args=args), redirect_stderr(
                StringIO()
            ), self.assertRaises(SystemExit):
                main(["bodmas", str(self.root), str(self.out), *args])
        self.assertFalse(self.out.exists())

    def test_no_known_or_eligible_families(self):
        d = pd.DataFrame({"month": ["2020-07"], "family": ["new"]})
        evaluate(self.root, d, ["old"], ["old"], True)
        result = json.loads((self.root / "metrics.json").read_text())
        self.assertIsNone(result["macro_f1"])
        self.assertEqual(result["unseen_share"], 1)
        self.assertEqual(json.loads((self.root / "fixed.json").read_text()), [])
        with self.assertRaises(ValueError):
            evaluate(self.root, d, ["new"], ["old"])

    def test_bad_byte_token_boundaries(self):
        p = self.root / "demo.bytes"
        p.write_text("00401000 A BBB\n")
        with self.assertRaises(ValueError):
            byte_image(p)

    def test_vision_gradients_and_overlay(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)
        model = architecture("cnn", 2)
        x = torch.rand(2, 3, 64, 64)
        loss = focal(model(x), torch.tensor([0, 1]))
        loss.backward()
        self.assertTrue(torch.isfinite(model[0].weight.grad).all())
        explain(model, x[0], self.root / "overlay.png")
        with Image.open(self.root / "overlay.png") as image:
            self.assertEqual(image.size, (128, 64))

    def test_train_restore_score_and_audit(self):
        # Two known families per month. A third family arrives only in July.
        dates = ["2020-04", "2020-05", "2020-07", "2020-08"]
        d = pd.DataFrame(
            [(m + "-01", f) for m in dates for f in ("A", "B") for _ in range(12)]
            + [("2020-07-02", "C")],
            columns=["timestamp", "family"],
        )
        d["sha"] = [f"{i:064x}" for i in d.index]
        x = np.random.default_rng(0).normal(size=(len(d), 2381)).astype("float32")
        x[24:, 0] += 100
        d.to_csv(self.root / "bodmas_metadata.csv", index=False)
        np.savez(self.root / "bodmas.npz", X=x, y=np.ones(len(d)))
        main(["bodmas", str(self.root), str(self.out), "--epochs", "1"])
        row, _ = audit_run(self.out)
        self.assertEqual(row["time"]["families"], 2)
        with np.load(self.out / "time/scale.npz") as scale:
            np.testing.assert_allclose(scale["mean"], x[:24].mean(axis=0, dtype=float))
        splits = self.out / "splits.csv"
        bad = pd.read_csv(splits)
        bad.loc[0, "digest"] = bad.loc[1, "digest"]
        bad.to_csv(splits, index=False)
        with self.assertRaisesRegex(ValueError, "Duplicate samples"):
            audit_run(self.out)
