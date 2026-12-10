import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent

video = ROOT / (
    "isl_dataset/hello/"
    "hello__ISL500__00195__Hello__session152__clip002.mp4"
)

Vision = mp.tasks.vision

options = Vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(ROOT / "hand_landmarker.task")
    ),
    running_mode=Vision.RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.2,
    min_hand_presence_confidence=0.2
)

cap = cv2.VideoCapture(str(video))
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
indices = np.linspace(0, total - 1, 30, dtype=int)

tiles = []

with Vision.HandLandmarker.create_from_options(options) as landmarker:
    for i, index in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        success, frame = cap.read()

        if not success:
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = landmarker.detect(mp_image)
        hands = result.hand_landmarks or []

        for hand in hands:
            for point in hand:
                x = int(point.x * frame.shape[1])
                y = int(point.y * frame.shape[0])
                cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)

        frame = cv2.resize(frame, (320, 180))

        cv2.putText(
            frame,
            f"Frame {i+1} | Hands: {len(hands)}",
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

        tiles.append(frame)

cap.release()

while len(tiles) < 30:
    tiles.append(np.zeros((180, 320, 3), dtype=np.uint8))

rows = [
    cv2.hconcat(tiles[i:i+6])
    for i in range(0, 30, 6)
]

preview = cv2.vconcat(rows)
cv2.imwrite("detection_preview.jpg", preview)

print("Preview saved: detection_preview.jpg")