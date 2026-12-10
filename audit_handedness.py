import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path("processed_data_v2")

for split in ["train", "validation", "test"]:
    folder = ROOT / split
    labels = pd.read_csv(folder / "labels.csv")

    print(f"\n{'=' * 15} {split.upper()} {'=' * 15}")

    for signer in sorted(labels["signer"].unique()):
        signer_data = labels[labels["signer"] == signer]

        left_present = 0
        right_present = 0
        total = 0

        for _, row in signer_data.iterrows():
            data = np.load(folder / row["filename"])

            left_present += np.sum(
                ~np.all(data[:, 0] == 0, axis=(1, 2))
            )

            right_present += np.sum(
                ~np.all(data[:, 1] == 0, axis=(1, 2))
            )

            total += len(data)

        print(
            f"{signer}: "
            f"Left present {left_present / total * 100:.1f}% | "
            f"Right present {right_present / total * 100:.1f}%"
        )