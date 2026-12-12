"""Recompute BODMAS scores from local predictions without loading model weights."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def require(condition, message):
    if not condition:
        raise ValueError(message)


def score(d, labels):
    labels = sorted(labels)
    cohort = d[d.family.isin(labels)]
    require(len(cohort) > 0, "Empty evaluation cohort")
    return float(
        f1_score(
            cohort.family,
            cohort.prediction,
            labels=labels,
            average="macro",
            zero_division=0,
        )
    )


def audit_run(root):
    config = json.loads((root / "config.json").read_text())
    d = pd.read_csv(root / "splits.csv", keep_default_na=False)
    require(d.digest.is_unique and d.sha.is_unique, "Duplicate samples")
    require(
        d.time.value_counts().sort_index().equals(d.random.value_counts().sort_index()),
        "Mismatched split sizes",
    )
    expected = np.select(
        [d.month < config["val"], d.month < config["test"]],
        ["train", "val"],
        default="test",
    )
    require(np.array_equal(expected, d.time), "Temporal leakage")
    row = {"seed": int(config["seed"])}
    predictions = {}
    for split in ("time", "random"):
        folder = root / split
        train = d[d[split] == "train"]
        test = d[d[split] == "test"]
        p = pd.read_csv(folder / "predictions.csv", keep_default_na=False)
        require(
            p.digest.is_unique and set(p.digest) == set(test.digest),
            "Test rows do not match split",
        )
        for field in ["family", "month"]:
            require(
                p[field].eq(p.digest.map(test.set_index("digest")[field])).all(),
                "Incorrect test metadata",
            )
        known = set(train.family)
        require(set(p.prediction) <= known, "Invalid prediction")
        k = p[p.family.isin(known)]
        predictions[split] = k
        value = score(k, set(k.family))
        metrics = json.loads((folder / "metrics.json").read_text())
        require(
            len(k) == metrics["known"]
            and len(p) == metrics["total"]
            and np.isclose(value, metrics["macro_f1"]),
            "Inconsistent macro-F1 or counts",
        )
        majority = train.family.value_counts().idxmax()
        row[split] = {
            "families": k.family.nunique(),
            "macro_f1": value,
            "majority_macro_f1": score(k.assign(prediction=majority), set(k.family)),
        }
        if split == "time":
            monthly = pd.read_csv(folder / "monthly.csv")
            counts = pd.crosstab(k.family, k.month).reindex(
                columns=sorted(p.month.unique()), fill_value=0
            )
            fixed = set(counts.index[counts.min(axis=1) >= 10])
            require(
                monthly.month.tolist() == list(counts.columns)
                and fixed == set(json.loads((folder / "fixed.json").read_text())),
                "Inconsistent monthly cohort",
            )
            row["monthly"] = {}
            for m in monthly.itertuples():
                part = k[k.month == m.month]
                f = score(part, fixed)
                require(
                    np.isclose(f, m.macro_f1)
                    and m.fixed_samples == part.family.isin(fixed).sum(),
                    "Monthly metric mismatch",
                )
                row["monthly"][m.month] = f
    return row, predictions


def compare(roots):
    runs = [audit_run(root) for root in roots]
    require(len({r["seed"] for r, _ in runs}) == len(runs), "Repeated seed")
    reference = runs[0][1]["time"].set_index("digest").family.sort_index()
    for _, parts in runs:
        require(
            reference.equals(parts["time"].set_index("digest").family.sort_index()),
            "Different known temporal test sets",
        )
    common = set.intersection(
        *(set(p.family) for _, parts in runs for p in parts.values())
    )
    for row, parts in runs:
        shared = set(parts["time"].digest) & set(parts["random"].digest)
        row["paired_samples"] = len(shared)
        for split, p in parts.items():
            paired = p[p.digest.isin(shared)]
            row[split]["paired_macro_f1"] = score(paired, set(paired.family))
            row[split]["paired_families"] = paired.family.nunique()
            row[split]["common_macro_f1"] = score(p, common)
            row[split]["common_samples"] = int(p.family.isin(common).sum())
    return {"common_families": len(common), "runs": [r for r, _ in runs]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.runs), indent=2, allow_nan=False))
