import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent

VIDEO = ROOT / (
    "isl_dataset/hello/"
    "hello__ISL500__00195__Hello__session152__clip002.mp4"
)

MODEL = ROOT / "hand_landmarker.task"
FRAMES = 30

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(MODEL)
    ),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3
)

cap = cv2.VideoCapture(str(VIDEO))
detected_data = []

with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:

    while True:
        success, frame = cap.read()

        if not success:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = landmarker.detect(image)

        if result.hand_landmarks:
            sequence_frame = np.zeros((2, 21, 3), dtype=np.float32)

            for hand_index, hand in enumerate(result.hand_landmarks):
                side = result.handedness[hand_index][0].category_name
                slot = 0 if side == "Left" else 1

                for j, point in enumerate(hand):
                    sequence_frame[slot, j] = [
                        point.x, point.y, point.z
                    ]

            detected_data.append(sequence_frame)

cap.release()

print("Frames with detected hands:", len(detected_data))

if len(detected_data) < FRAMES:
    print("Not enough detected frames for extraction.")
else:
    indices = np.linspace(
        0, len(detected_data) - 1,
        FRAMES,
        dtype=int
    )

    sequence = np.array(
        [detected_data[i] for i in indices],
        dtype=np.float32
    )

    output = ROOT / "hello_test.npy"
    np.save(output, sequence)

    print("Saved:", output.name)
    print("Shape:", sequence.shape)