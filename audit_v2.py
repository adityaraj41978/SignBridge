import numpy as np
from pathlib import Path

ROOT = Path("processed_data_v2")

for split in ["train", "validation", "test"]:
    files = list((ROOT / split).glob("*.npy"))

    counts = []

    for file in files:
        data = np.load(file)
        detected = np.any(data != 0, axis=(1, 2, 3))
        counts.append(np.sum(detected))

    print(f"\n{split.upper()}")
    print("Videos:", len(files))
    print("Average detected frames:", round(np.mean(counts), 2))
    print("Minimum detected frames:", min(counts))
    print("Videos with fewer than 20 frames:", sum(c < 20 for c in counts))