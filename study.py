import argparse
import hashlib
import json
import re
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))


def metrics(y, pred, labels=None):
    labels = sorted(set(y)) if labels is None else list(labels)
    if not labels:
        return None, pd.DataFrame()
    p, r, f, n = precision_recall_fscore_support(
        y, pred, labels=labels, zero_division=0
    )
    table = pd.DataFrame(
        dict(
            family=labels,
            precision=p,
            recall=r,
            f1=f,
            correct=np.rint(n * r).astype(int),
            support=n,
        )
    )
    return float(f.mean()), table


def evaluate(out, frame, pred, known, monthly=False):
    if frame.empty or len(pred) != len(frame) or not set(pred).issubset(known):
        raise ValueError("Expected one training-label prediction per test sample")
    d = frame.copy()
    d["prediction"] = pred
    d["known"] = d.family.isin(known)
    d["correct"] = d.family == d.prediction
    d.to_csv(out / "predictions.csv", index=False)
    labels = sorted(set(known) | set(d.family))
    cm = confusion_matrix(d.family, pred, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(out / "confusion.csv")
    k = d[d.known]
    score, _ = metrics(k.family, k.prediction)
    _, detail = metrics(d.family, pred)
    detail["known"] = detail.family.isin(known)
    detail.to_csv(out / "families.csv", index=False)
    result = dict(
        total=len(d),
        known=len(k),
        unseen_share=float(1 - d.known.mean()),
        accuracy=float(k.correct.mean()) if len(k) else None,
        macro_f1=score,
        all_accuracy=float(d.correct.mean()),
    )
    if monthly:
        months = sorted(d.month.unique())
        counts = pd.crosstab(k.family, k.month).reindex(columns=months, fill_value=0)
        expected = pd.period_range(months[0], months[-1], freq="M").astype(str).tolist()
        if months != expected:
            raise ValueError("Missing month in test window")
        fixed = counts.index[counts.min(axis=1) >= 10].tolist()
        save(out / "fixed.json", fixed)
        rows, details = [], []
        for m, g in d.groupby("month"):
            sub = g[g.family.isin(fixed)]
            f, _ = metrics(sub.family, sub.prediction, fixed)
            _, t = metrics(g.family, g.prediction)
            details.append(
                t.assign(
                    month=m, fixed=t.family.isin(fixed), known=t.family.isin(known)
                )
            )
            rows.append(
                dict(
                    month=m,
                    total=len(g),
                    unseen=int((~g.known).sum()),
                    unseen_share=1 - g.known.mean(),
                    fixed_families=len(fixed),
                    fixed_samples=len(sub),
                    macro_f1=f,
                )
            )
        pd.DataFrame(rows).to_csv(out / "monthly.csv", index=False)
        pd.concat(details).to_csv(out / "monthly_families.csv", index=False)
    save(out / "metrics.json", result)
    print(out, result, flush=True)


def fit(model, train, val, names, out, args, loss_fn, sampler=None):
    out.mkdir(parents=True)
    model.to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loader = DataLoader(
        train, batch_size=args.batch, sampler=sampler, shuffle=sampler is None
    )
    best, history = -1, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x.to(args.device)), y.to(args.device))
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        y, p = predict(model, val, args)
        mask = y >= 0
        f, _ = metrics(y[mask], p[mask])
        if f is None:
            raise ValueError("Validation contains no training families")
        history.append(dict(epoch=epoch, loss=total / len(train), val_macro_f1=f))
        if f > best:
            best = f
            torch.save(
                dict(state=model.state_dict(), families=names, epoch=epoch),
                out / "best.pt",
            )
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    model.load_state_dict(
        torch.load(out / "best.pt", map_location=args.device, weights_only=True)[
            "state"
        ]
    )
    return best


@torch.no_grad()
def predict(model, dataset, args):
    model.eval()
    y, p = [], []
    for x, labels in DataLoader(dataset, batch_size=args.batch):
        y.extend(labels.tolist())
        p.extend(model(x.to(args.device)).argmax(1).cpu().tolist())
    return np.array(y), np.array(p)


def dedup(d, out):
    conflicts = d.groupby("digest").family.transform("nunique") > 1
    drop = conflicts | d.duplicated("digest")
    d[drop].assign(conflict=conflicts[drop]).to_csv(out / "removed.csv", index=False)
    return d[~drop].copy()


def chronological(frame):
    d = frame.copy()
    utc = pd.to_datetime(d.timestamp, utc=True, format="mixed", errors="raise")
    if utc.isna().any():
        raise ValueError("Missing timestamp")
    d["month"] = utc.dt.strftime("%Y-%m")
    return d.loc[utc.sort_values(kind="stable").index]


def temporal(args):
    root, out = args.data, args.out
    d = pd.read_csv(root / "bodmas_metadata.csv", keep_default_na=False)
    if (
        not {"sha", "timestamp", "family"}.issubset(d.columns)
        or not d.loc[d.family != "", "sha"].str.fullmatch(r"[0-9a-fA-F]{64}").all()
    ):
        raise ValueError("Expected SHA-256, timestamp and family metadata")
    d["sha"] = d.sha.str.lower()
    d["family"] = d.family.str.strip()
    with np.load(root / "bodmas.npz", allow_pickle=False) as z:
        y = z["y"].reshape(-1)
        if not np.array_equal(y, (d.family != "").astype(int)):
            raise ValueError("metadata and malware flags disagree")
        x = z["X"]
    if x.shape != (len(d), 2381):
        raise ValueError("Invalid feature dimensions")
    d = d[(y == 1) & (d.family != "unknown")].copy()
    if d.empty or not np.isfinite(x).all():
        raise ValueError("Expected nonempty data and finite features")
    d = chronological(d)
    d["digest"] = [hashlib.sha256(x[i].tobytes()).hexdigest() for i in d.index]
    if d.sha.duplicated().any():
        raise ValueError("Repeated SHA in source, check row alignment")
    d = dedup(d, out)
    d["time"] = np.select(
        [d.month < args.val, d.month < args.test], ["train", "val"], default="test"
    )
    if d.time.nunique() != 3:
        raise ValueError("Expected three nonempty time partitions")
    if d.loc[d.time == "test", "month"].min() != args.test:
        raise ValueError("No samples in first test month")
    d["random"] = np.random.default_rng(args.seed).permutation(d.time)
    d.to_csv(out / "splits.csv", index_label="source_row")
    for split in ["time", "random"]:
        torch.manual_seed(args.seed)
        tr, va, te = [d[d[split] == s] for s in ["train", "val", "test"]]
        names = sorted(tr.family.unique().tolist())
        ids = {f: i for i, f in enumerate(names)}
        scale = StandardScaler().fit(x[tr.index])

        def dataset(g):
            a = scale.transform(x[g.index]).clip(-10, 10).astype("float32")
            return TensorDataset(
                torch.from_numpy(a), torch.tensor([ids.get(f, -1) for f in g.family])
            )

        model = nn.Sequential(
            nn.Linear(2381, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, len(names)),
        )
        folder = out / split
        fit(model, dataset(tr), dataset(va), names, folder, args, nn.CrossEntropyLoss())
        np.savez(folder / "scale.npz", mean=scale.mean_, scale=scale.scale_)
        _, p = predict(model, dataset(te), args)
        evaluate(folder, te, np.array(names)[p], names, split == "time")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["bodmas", "malimg", "big"])
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--val", default="2020-05")
    parser.add_argument("--test", default="2020-07")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if (
        not all(
            re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", m) for m in (args.val, args.test)
        )
        or args.val >= args.test
    ):
        parser.error("Expected --val < --test in YYYY-MM format")
    if (
        args.epochs < 1
        or args.size < 32
        or not 0 <= args.seed < 2**32
        or (args.batch is not None and args.batch < 1)
        or (args.lr is not None and not 0 < args.lr < float("inf"))
    ):
        parser.error(
            "Invalid epochs, image size (minimum 32), seed, batch or learning rate"
        )
    if not args.data.is_dir() or args.out.exists():
        parser.error("Provide an existing data directory and a new output directory")
    args.batch = args.batch or (256 if args.task == "bodmas" else 32)
    args.lr = args.lr or (0.001 if args.task == "bodmas" else 0.0003)
    args.out.mkdir(parents=True)
    save(args.out / "config.json", {k: str(v) for k, v in vars(args).items()})
    save(
        args.out / "environment.json",
        dict(
            python=platform.python_version(),
            machine=platform.machine(),
            versions={
                k: version(k)
                for k in (
                    "numpy",
                    "pandas",
                    "scikit-learn",
                    "torch",
                    "torchvision",
                    "Pillow",
                )
            },
            source_sha256={
                n: hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
                for n in ("study.py", "vision.py")
            },
        ),
    )
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    if args.task == "bodmas":
        temporal(args)
    else:
        from vision import experiment

        experiment(args, fit, predict, evaluate, dedup)


if __name__ == "__main__":
    main()
