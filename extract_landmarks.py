


import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "hand_landmarker.task"

FRAMES = 30
MIN_DETECTED_FRAMES = 10
OUTPUT = ROOT / "processed_data_v2"
OUTPUT.mkdir(exist_ok=True)

Vision = mp.tasks.vision

options = Vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=Vision.RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3
)


def extract_sequence(video_path, landmarker):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        return None

    frame_data = []
    detected_indices = []

    frame_number = 0

    while True:
        success, frame = cap.read()

        if not success:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = landmarker.detect(mp_image)

        current_frame = np.zeros(
            (2, 21, 3), dtype=np.float32
        )

        if result.hand_landmarks:
            detected_indices.append(frame_number)

            for hand_index, hand in enumerate(result.hand_landmarks):
                side = result.handedness[hand_index][0].category_name
                slot = 0 if side == "Left" else 1

                for j, point in enumerate(hand):
                    current_frame[slot, j] = [
                        point.x, point.y, point.z
                    ]

        frame_data.append(current_frame)
        frame_number += 1

    cap.release()

    if len(detected_indices) < MIN_DETECTED_FRAMES:
        return None

    first = detected_indices[0]
    last = detected_indices[-1]

    selected_indices = np.linspace(
        first, last, FRAMES, dtype=int
    )

    sequence = np.array(
        [frame_data[i] for i in selected_indices],
        dtype=np.float32
    )

    return sequence


with Vision.HandLandmarker.create_from_options(options) as landmarker:

    for csv_file in [
        "train.csv",
        "validation.csv",
        "test.csv"
    ]:

        df = pd.read_csv(ROOT / csv_file)

        split_name = csv_file.replace(".csv", "")
        split_folder = OUTPUT / split_name
        split_folder.mkdir(exist_ok=True)

        print(f"\nProcessing {split_name}...")

        successful = 0
        failed = 0
        labels = []

        for _, row in df.iterrows():

            video_path = ROOT / row["video"]

            if not video_path.exists():
                print("Missing video:", video_path)
                failed += 1
                continue

            sequence = extract_sequence(
                video_path, landmarker
            )

            if sequence is None:
                print("Insufficient hand detections:", video_path)
                failed += 1
                continue

            output_name = (
                Path(row["video"]).stem + ".npy"
            )

            np.save(
                split_folder / output_name,
                sequence
            )

            labels.append({
                "filename": output_name,
                "word": row["word"],
                "signer": row["signer"]
            })

            successful += 1

        pd.DataFrame(labels).to_csv(
            split_folder / "labels.csv",
            index=False
        )

        print("Successful:", successful)
        print("Failed:", failed)

print("\nNew extraction complete!")
