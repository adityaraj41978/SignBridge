import numpy as np
from pathlib import Path

ROOT = Path("processed_data")

for split in ["train", "validation", "test"]:
    files = list((ROOT / split).glob("*.npy"))

    frame_counts = []
    poor_files = []

    for file in files:
        data = np.load(file)

        detected = np.any(data != 0, axis=(1, 2, 3))
        count = int(np.sum(detected))

        frame_counts.append(count)

        if count < 20:
            poor_files.append((file.name, count))

    print(f"\n{split.upper()}")
    print("Total videos:", len(files))
    print("Average detected frames:",
          round(np.mean(frame_counts), 2))
    print("Minimum detected frames:", min(frame_counts))
    print("Videos with fewer than 20 detected frames:",
          len(poor_files))

    print("Examples:")
    for name, count in poor_files[:10]:
        print(f"  {name}: {count}/30")