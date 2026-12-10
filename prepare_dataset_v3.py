import numpy as np
import pandas as pd
import json
from pathlib import Path

DATA = Path("model_data_v3")
OUTPUT = Path("model_data_v3")

# Build a consistent class mapping from training labels
train_df = pd.read_csv(DATA / "train" / "labels.csv")
classes = sorted(train_df["word"].unique())

class_mapping = {word: i for i, word in enumerate(classes)}

with open(OUTPUT / "class_mapping.json", "w") as f:
    json.dump(class_mapping, f, indent=4)


def prepare_split(split):
    folder = DATA / split
    df = pd.read_csv(folder / "labels.csv")

    X, y = [], []

    for _, row in df.iterrows():
        sequence = np.load(folder / row["filename"])
        X.append(sequence)
        y.append(class_mapping[row["word"]])

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


for split in ["train", "validation", "test"]:
    X, y = prepare_split(split)

    np.save(OUTPUT / f"X_{split}.npy", X)
    np.save(OUTPUT / f"y_{split}.npy", y)

    print(split, X.shape, y.shape)

print("Classes:", len(class_mapping))
print("Dataset preparation complete.")