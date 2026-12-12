"""Generate artificial BIG-format text for integration testing only."""

from pathlib import Path
import numpy as np
import pandas as pd


def generate(path):
    path.mkdir(parents=True)
    rng = np.random.default_rng(137)
    records = []
    for family in range(1, 10):
        for i in range(10 + 2 * family):
            name = f"demo_{family}_{i}"
            records.append((name, family))
            a = rng.integers(0, 256, (32, 256), dtype=np.uint8)
            a[:, family * 20 : family * 20 + 20] = family * 25
            with (path / (name + ".bytes")).open("w") as file:
                for j, row in enumerate(a.reshape(-1, 16)):
                    file.write(f"{16*j:08X} " + row.tobytes().hex(" ") + "\n")
    pd.DataFrame(records, columns=["Id", "Class"]).to_csv(
        path / "trainLabels.csv", index=False
    )


if __name__ == "__main__":
    generate(Path("data/synthetic"))
