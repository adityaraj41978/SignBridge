import numpy as np
from pathlib import Path

ROOT = Path("processed_data_v2")

for split in ["train", "validation", "test"]:
    folder = ROOT / split
    files = list(folder.glob("*.npy"))

    empty_frames = 0
    total_frames = 0
    missing_left = 0
    missing_right = 0

    for file in files:
        data = np.load(file)  # (30, 2, 21, 3)

        for frame in data:
            total_frames += 1

            left_missing = np.all(frame[0] == 0)
            right_missing = np.all(frame[1] == 0)

            if left_missing:
                missing_left += 1

            if right_missing:
                missing_right += 1

            if left_missing and right_missing:
                empty_frames += 1

    print(f"\n{split.upper()}")
    print("Total frames:", total_frames)
    print("Completely empty frames:", empty_frames)
    print("Frames missing left hand:", missing_left)
    print("Frames missing right hand:", missing_right)
    print(
        "Empty frame percentage:",
        round(empty_frames / total_frames * 100, 2), "%"
    )