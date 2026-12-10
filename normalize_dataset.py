import numpy as np
from pathlib import Path

SOURCE = Path("processed_data_v2")
OUTPUT = Path("model_data_v3")

OUTPUT.mkdir(exist_ok=True)

def normalize_hand(hand):
    # hand shape: (21, 3)

    if np.all(hand == 0):
        return np.zeros_like(hand)

    # Make wrist the origin
    hand = hand.copy()
    hand = hand - hand[0]

    # Scale using maximum absolute coordinate
    scale = np.max(np.abs(hand))

    if scale > 0:
        hand = hand / scale

    return hand


def normalize_sequence(sequence):
    # Shape: (30, 2, 21, 3)
    result = np.zeros_like(sequence)

    for frame in range(30):
        for hand_slot in range(2):
            result[frame, hand_slot] = normalize_hand(
                sequence[frame, hand_slot]
            )

    return result


for split in ["train", "validation", "test"]:
    source_folder = SOURCE / split
    output_folder = OUTPUT / split
    output_folder.mkdir(exist_ok=True)

    X = []
    labels = np.loadtxt(
        source_folder / "labels.csv",
        delimiter=",",
        skiprows=1,
        dtype=str
    )

    # Read the CSV with pandas to preserve filenames and labels
    import pandas as pd
    df = pd.read_csv(source_folder / "labels.csv")

    for _, row in df.iterrows():
        sequence = np.load(source_folder / row["filename"])
        sequence = sequence.reshape(30, 2, 21, 3)

        normalized = normalize_sequence(sequence)

        np.save(
            output_folder / row["filename"],
            normalized.reshape(30, 126)
        )

    df.to_csv(output_folder / "labels.csv", index=False)

    print(f"{split}: processed {len(df)} sequences")

print("\nNormalization complete.")