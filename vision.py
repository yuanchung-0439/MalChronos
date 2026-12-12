import hashlib
import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import TensorDataset, WeightedRandomSampler
from torchvision.models import resnet18, ResNet18_Weights


def byte_image(path):
    pixels = bytearray()
    with path.open("rb") as stream:
        for line in stream:
            fields = line.split()
            if not fields:
                continue
            if (
                not re.fullmatch(rb"[0-9A-Fa-f]{8}", fields[0])
                or not 2 <= len(fields) <= 17
                or not all(
                    token == b"??" or re.fullmatch(rb"[0-9A-Fa-f]{2}", token)
                    for token in fields[1:]
                )
            ):
                raise ValueError(f"Invalid BIG row in {path}")
            data = b"".join(fields[1:]).replace(b"??", b"00")
            pixels.extend(bytes.fromhex(data.decode("ascii")))
    if not pixels:
        raise ValueError("Empty input")
    pixels.extend(bytes(-len(pixels) % 256))
    return Image.frombytes("L", (256, len(pixels) // 256), bytes(pixels))


def sources(args):
    root = args.data
    if args.task == "big":
        labels = pd.read_csv(root / "trainLabels.csv", dtype=str)
        if (
            not {"Id", "Class"}.issubset(labels)
            or labels[["Id", "Class"]].isna().any().any()
            or not labels.Id.is_unique
        ):
            raise ValueError("Expected unique BIG identifiers and complete labels")
        paths = {}
        for path in root.rglob("*.bytes"):
            if path.stem in paths:
                raise ValueError("Ambiguous BIG filename")
            paths[path.stem] = path
        if not set(labels.Id) <= set(paths):
            raise ValueError("Missing BIG files for labeled IDs")
        for row in labels.itertuples():
            yield row.Id, row.Class, byte_image(paths[row.Id])
    else:
        for p in sorted(root.rglob("*.png")):
            yield str(p.relative_to(root)), p.parent.name, Image.open(
                p, formats=["PNG"]
            ).convert("L")
        for path in sorted(root.glob("*.zip")):
            with zipfile.ZipFile(path) as z:
                for name in sorted(z.namelist()):
                    if name.lower().endswith(".png") and not Path(name).name.startswith(
                        "."
                    ):
                        yield path.name + "/" + name, Path(
                            name
                        ).parent.name, Image.open(
                            io.BytesIO(z.read(name)), formats=["PNG"]
                        ).convert(
                            "L"
                        )


def architecture(key, n, pretrained=True):
    if key == "cnn":
        layers = []
        channels = 3
        for width in [16, 32, 64]:
            layers.extend(
                [
                    nn.Conv2d(channels, width, 3, padding=1),
                    nn.BatchNorm2d(width),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                ]
            )
            channels = width
        return nn.Sequential(
            *layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, n)
        )
    weights = ResNet18_Weights.DEFAULT if key == "imagenet" and pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, n)
    return model


def focal(logits, y):
    ce = nn.functional.cross_entropy(logits, y, reduction="none")
    return ((1 - (-ce).exp()).square() * ce).mean()


def explain(model, x, path):
    acts = []
    layer = model[-4] if isinstance(model, nn.Sequential) else model.layer3
    handle = layer.register_forward_hook(lambda m, i, o: acts.append(o))
    model.eval()
    try:
        logits = model(x[None])
        grad = torch.autograd.grad(logits.max(), acts[0])[0]
        cam = (acts[0] * grad.mean((2, 3), keepdim=True)).sum(1, keepdim=True).relu()
        cam = nn.functional.interpolate(
            cam, size=x.shape[-2:], mode="bilinear", align_corners=False
        )
        heat = (cam / (cam.max() + 1e-8)).detach().cpu().numpy()[0, 0]
        gray = (x[0] * 0.229 + 0.485).clamp(0, 1).cpu().numpy()
        base = np.repeat(gray[:, :, None], 3, axis=2)
        overlay = base * (1 - 0.75 * heat[:, :, None]) + heat[:, :, None] * [
            0.75,
            0.12,
            0,
        ]
        Image.fromarray((np.hstack([base, overlay]) * 255).astype("uint8")).save(path)
    finally:
        handle.remove()


def experiment(args, fit, predict, evaluate, dedup):
    rows, images = [], []
    for sample, family, im in sources(args):
        a = np.asarray(im.resize((args.size, args.size), Image.Resampling.BILINEAR))
        rows.append(
            (
                sample,
                family,
                im.width,
                im.height,
                hashlib.sha256(a.tobytes()).hexdigest(),
            )
        )
        images.append(a)
    if not rows or any(not r[1] for r in rows):
        raise ValueError("Expected labeled images in family folders")
    d = dedup(
        pd.DataFrame(rows, columns=["sample", "family", "width", "height", "digest"]),
        args.out,
    )
    rare = d.groupby("family").family.transform("size") < 7
    train_only, d = d[rare], d[~rare]
    if d.family.nunique() < 2:
        raise ValueError("Need at least two families with seven distinct images each")
    train, rest = train_test_split(
        d, test_size=0.3, stratify=d.family, random_state=args.seed
    )
    val, test = train_test_split(
        rest, test_size=0.5, stratify=rest.family, random_state=args.seed
    )
    train = pd.concat([train, train_only])
    if args.size == 32 and (args.batch == 1 or len(train) % args.batch == 1):
        raise ValueError("32px ResNet training requires at least two samples per batch")
    counts = train.family.value_counts().sort_index()
    names = list(counts.index)
    minority = counts[counts <= counts.quantile(0.25)].index
    counts.rename("train_count").to_frame().assign(
        minority=counts.index.isin(minority)
    ).to_csv(args.out / "distribution.csv")
    pd.concat(
        [
            g.assign(split=s)
            for g, s in zip([train, val, test], ["train", "val", "test"])
        ]
    ).to_csv(args.out / "splits.csv", index=False)

    def dataset(g):
        x = (
            torch.from_numpy(np.stack([images[i] for i in g.index])).float()[:, None]
            / 255
        )
        x = (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor(
            [0.229, 0.224, 0.225]
        )[:, None, None]
        return TensorDataset(x, torch.tensor([names.index(f) for f in g.family]))

    tr, va, te = map(dataset, [train, val, test])
    weights = torch.tensor(1 / counts.to_numpy(), dtype=torch.float)
    scores = {}

    def run(key, method):
        torch.manual_seed(args.seed)
        model = architecture(key, len(names))
        sampler = None
        loss = nn.CrossEntropyLoss()
        if method == "weighted":
            loss = nn.CrossEntropyLoss(weight=weights.to(args.device))
        elif method == "focal":
            loss = focal
        elif method == "oversample":
            sampler = WeightedRandomSampler(
                weights[tr.tensors[1]], len(tr), replacement=True
            )
        folder = args.out / (key + "_" + method)
        scores[folder.name] = fit(model, tr, va, names, folder, args, loss, sampler)
        print(folder, scores[folder.name], flush=True)

    for key in ["cnn", "resnet", "imagenet"]:
        run(key, "ce")
    winner = max(scores, key=scores.get).split("_")[0]
    if args.task == "big":
        for method in ["weighted", "focal", "oversample"]:
            run(winner, method)
    pd.Series(scores, name="val_macro_f1").to_csv(args.out / "validation.csv")
    for name in scores:
        folder = args.out / name
        model = architecture(name.split("_")[0], len(names), False).to(args.device)
        model.load_state_dict(
            torch.load(folder / "best.pt", map_location=args.device, weights_only=True)[
                "state"
            ]
        )
        y, p = predict(model, te, args)
        evaluate(folder, test, np.array(names)[p], names)
        table = pd.read_csv(folder / "families.csv", dtype={"family": str})
        table[table.family.isin(minority)].to_csv(folder / "minority.csv", index=False)
        for i in np.flatnonzero(y != p)[:6]:
            explain(model, te[i][0].to(args.device), folder / f"error_row_{i}.png")
