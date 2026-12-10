import numpy as np
import pandas as pd
from pathlib import Path
import json

ROOT = Path("processed_data_v2")
OUTPUT = Path("model_data")

OUTPUT.mkdir(exist_ok=True)

# Create a consistent class-to-number mapping
train_labels = pd.read_csv(ROOT / "train" / "labels.csv")
classes = sorted(train_labels["word"].unique())

class_to_id = {word: i for i, word in enumerate(classes)}

with open(OUTPUT / "class_mapping.json", "w") as f:
    json.dump(class_to_id, f, indent=4)


def load_split(split):
    folder = ROOT / split
    labels = pd.read_csv(folder / "labels.csv")

    X, y = [], []

    for _, row in labels.iterrows():
        sequence = np.load(folder / row["filename"])

        if sequence.shape != (30, 2, 21, 3):
            print("Unexpected shape:", row["filename"], sequence.shape)
            continue

        X.append(sequence.reshape(30, 126))
        y.append(class_to_id[row["word"]])

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


for split in ["train", "validation", "test"]:
    X, y = load_split(split)

    np.save(OUTPUT / f"X_{split}.npy", X)
    np.save(OUTPUT / f"y_{split}.npy", y)

    print(
        split.upper(),
        "X:", X.shape,
        "y:", y.shape,
        "classes:", len(np.unique(y))
    )

print("\nDataset preparation complete.")