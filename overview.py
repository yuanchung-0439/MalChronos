"""Build the README figure offline. Pass a results directory to refresh the snapshot."""

import csv
import json
import sys
from pathlib import Path

docs = Path(__file__).resolve().parent / "docs"
snapshot = docs / "summary.json"


def collect(root):
    scores = {}
    for name in [
        "bodmas/random",
        "bodmas/time",
        "malimg/cnn_ce",
        "malimg/resnet_ce",
        "malimg/imagenet_ce",
    ]:
        scores[name] = json.loads((root / name / "metrics.json").read_text())
    with (root / "bodmas/time/monthly.csv").open() as f:
        scores["months"] = list(csv.DictReader(f))
    snapshot.write_text(json.dumps(scores, indent=2) + "\n")


def draw(data):
    months = data["months"]
    if not months or any(not r["macro_f1"] for r in months):
        raise ValueError("The monthly chart requires a nonempty fixed cohort.")
    height = 155 + max(len(months), 3) * 48
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 {height}" font-family="sans-serif" fill="#eef6fc">',
        "<title>BODMAS · Macro-F1 by split and month</title>",
        f'<rect width="940" height="{height}" rx="16" fill="#102439"/>',
        '<text x="34" y="42" font-size="15" letter-spacing="2" fill="#71dfc6">FAMILYDRIFT   /   BODMAS</text>',
        '<text x="34" y="85" font-size="21">Known families by split</text>',
        f'<text x="490" y="85" font-size="21">Fixed cohort · {int(months[0]["fixed_families"])} families</text>',
        f'<path d="M460 66V{height-35}" stroke="#3b5269"/>',
    ]

    def bar(x, y, label, f, color):
        lines.extend(
            [
                f'<text x="{x}" y="{y}" font-size="16">{label}</text>',
                f'<rect x="{x+92}" y="{y-14}" width="225" height="15" rx="4" fill="#2c425a"/>',
                f'<rect x="{x+92}" y="{y-14}" width="{225*f:.2f}" height="15" rx="4" fill="{color}"/>',
                f'<text x="{x+330}" y="{y}" font-size="17">{f:.4f}</text>',
            ]
        )

    for i, name in enumerate(["random", "time"]):
        bar(
            34,
            133 + i * 48,
            name.title(),
            data["bodmas/" + name]["macro_f1"],
            "#8bbefa",
        )
    for i, row in enumerate(months):
        bar(490, 133 + i * 48, row["month"], float(row["macro_f1"]), "#71dfc6")
    lines.append(
        '<text x="34" y="232" font-size="15" fill="#adc5d7">Macro-F1   /   0–1</text></svg>'
    )
    (docs / "overview.svg").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        collect(Path(sys.argv[1]))
    draw(json.loads(snapshot.read_text()))
