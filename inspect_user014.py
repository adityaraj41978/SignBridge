import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path("processed_data_v2/test")
labels = pd.read_csv(ROOT / "labels.csv")

user = labels[labels["signer"] == "User014"]

for _, row in user.head(10).iterrows():
    data = np.load(ROOT / row["filename"])

    left = np.sum(~np.all(data[:, 0] == 0, axis=(1, 2)))
    right = np.sum(~np.all(data[:, 1] == 0, axis=(1, 2)))

    print(
        row["word"],
        "| Left:", left,
        "| Right:", right,
        "| File:", row["filename"]
    )