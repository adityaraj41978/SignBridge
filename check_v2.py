import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path("processed_data_v2")

for split in ["train", "validation", "test"]:
    folder = ROOT / split
    labels = pd.read_csv(folder / "labels.csv")

    print(f"\n{split.upper()}")
    print("Label entries:", len(labels))
    print("Unique classes:", labels["word"].nunique())
    print("Unique signers:", labels["signer"].nunique())

    missing = 0

    for filename in labels["filename"]:
        if not (folder / filename).exists():
            missing += 1

    print("Missing files:", missing)