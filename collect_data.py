
import cv2
import mediapipe as mp
import numpy as np
import os
import time

LABEL = "sign_1"
FRAMES_PER_SEQUENCE = 30
COUNTDOWN_SECONDS = 3

DATA_DIR = os.path.join("dataset", LABEL)
os.makedirs(DATA_DIR, exist_ok=True)

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6
)

connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


def extract_landmarks(result):
    data = np.zeros((2, 21, 3), dtype=np.float32)

    for i, hand in enumerate(result.hand_landmarks):
        handedness = result.handedness[i][0].category_name
        hand_index = 0 if handedness == "Left" else 1

        for j, landmark in enumerate(hand):
            data[hand_index, j] = [
                landmark.x,
                landmark.y,
                landmark.z
            ]

    return data


def draw_landmarks(frame, result):
    height, width, _ = frame.shape

    for hand in result.hand_landmarks:
        points = [
            (int(lm.x * width), int(lm.y * height))
            for lm in hand
        ]

        for start, end in connections:
            cv2.line(
                frame, points[start], points[end],
                (0, 255, 0), 2
            )

        for point in points:
            cv2.circle(frame, point, 4, (0, 0, 255), -1)


cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Camera could not be opened!")

existing = [
    f for f in os.listdir(DATA_DIR)
    if f.endswith(".npy")
]

sequence_number = len(existing)

recording = False
countdown_start = None
sequence = []

print("SignBridge Dataset Collector")
print("Press S to start recording.")
print("Press Q to quit.")

try:
    with HandLandmarker.create_from_options(options) as landmarker:

        while True:
            success, frame = cap.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = time.monotonic_ns() // 1_000_000
            result = landmarker.detect_for_video(
                mp_image, timestamp
            )

            draw_landmarks(frame, result)

            if countdown_start is not None:
                elapsed = time.time() - countdown_start
                remaining = COUNTDOWN_SECONDS - int(elapsed)

                if elapsed >= COUNTDOWN_SECONDS:
                    recording = True
                    countdown_start = None
                    sequence = []

            if recording:
                if result.hand_landmarks:
                    sequence.append(extract_landmarks(result))

                cv2.putText(
                    frame,
                    f"Valid frames: {len(sequence)}/{FRAMES_PER_SEQUENCE}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 0, 255), 2
                )

                if len(sequence) >= FRAMES_PER_SEQUENCE:
                    filename = os.path.join(
                        DATA_DIR,
                        f"{LABEL}_{sequence_number}.npy"
                    )

                    np.save(filename, np.array(sequence))

                    print("Saved:", filename)

                    sequence_number += 1
                    sequence = []
                    recording = False

            elif countdown_start is not None:
                cv2.putText(
                    frame,
                    f"Get ready: {remaining}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 255), 2
                )

            else:
                cv2.putText(
                    frame,
                    "Press S to record",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 0), 2
                )

            cv2.imshow("SignBridge Dataset Collector", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("s") and not recording and countdown_start is None:
                countdown_start = time.time()

            elif key == ord("q"):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()

print("Dataset collection stopped.")
