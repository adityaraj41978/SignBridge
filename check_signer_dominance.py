import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path("processed_data_v2")

for split in ["train", "validation", "test"]:
    folder = ROOT / split
    labels = pd.read_csv(folder / "labels.csv")

    print(f"\n{'=' * 12} {split.upper()} {'=' * 12}")

    for signer in sorted(labels["signer"].unique()):
        rows = labels[labels["signer"] == signer]

        left_only = 0
        right_only = 0
        both = 0
        neither = 0

        for _, row in rows.iterrows():
            data = np.load(folder / row["filename"])

            left = ~np.all(data[:, 0] == 0, axis=(1, 2))
            right = ~np.all(data[:, 1] == 0, axis=(1, 2))

            left_only += np.sum(left & ~right)
            right_only += np.sum(right & ~left)
            both += np.sum(left & right)
            neither += np.sum(~left & ~right)

        total = left_only + right_only + both + neither

        if left_only > right_only:
            dominant = "LEFT"
        elif right_only > left_only:
            dominant = "RIGHT"
        else:
            dominant = "UNCLEAR"

        print(
            f"{signer}: {dominant} | "
            f"Left-only: {left_only / total * 100:.1f}% | "
            f"Right-only: {right_only / total * 100:.1f}% | "
            f"Both: {both / total * 100:.1f}%"
        )