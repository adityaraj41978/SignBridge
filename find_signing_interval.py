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
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3
)

cap = cv2.VideoCapture(str(video))

fps = cap.get(cv2.CAP_PROP_FPS)
detected_frames = []

with Vision.HandLandmarker.create_from_options(options) as landmarker:
    frame_number = 0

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
            detected_frames.append(frame_number)

        frame_number += 1

cap.release()

if detected_frames:
    first = detected_frames[0]
    last = detected_frames[-1]

    print("Total video frames:", frame_number)
    print("Frames with detected hands:", len(detected_frames))
    print("First detected frame:", first)
    print("Last detected frame:", last)
    print("Active interval:",
          round(first / fps, 2), "to",
          round(last / fps, 2), "seconds")
else:
    print("No hands detected in the video.")