

import cv2
import mediapipe as mp
import numpy as np
import time
from pathlib import Path

# ---------------- SETTINGS ----------------

MODEL_PATH = Path(__file__).parent / "hand_landmarker.task"

NUM_HANDS = 2
SMOOTHING = 0.35       # Lower = smoother, but slower to react
RETENTION_TIME = 0.8   # Keep missing hand briefly (seconds)

# Hand landmark connections
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19),
    (19, 20)
]

# One tracking state for each hand
hands = {
    "Left": {"landmarks": None, "last_seen": 0},
    "Right": {"landmarks": None, "last_seen": 0}
}

# ---------------- MEDIAPIPE ----------------

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
    running_mode=RunningMode.VIDEO,
    num_hands=NUM_HANDS,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3,
    min_tracking_confidence=0.3
)

# ---------------- DRAWING ----------------

def draw_hand(frame, landmarks):
    height, width, _ = frame.shape

    points = []

    for landmark in landmarks:
        x = int(landmark[0] * width)
        y = int(landmark[1] * height)
        points.append((x, y))

    # Draw connections
    for start, end in CONNECTIONS:
        cv2.line(
            frame,
            points[start],
            points[end],
            (0, 255, 0),
            2
        )

    # Draw red landmarks
    for point in points:
        cv2.circle(frame, point, 5, (0, 0, 255), -1)


# ---------------- MAIN PROGRAM ----------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open webcam.")
    raise SystemExit

print("Hand tracking started. Press Q to quit.")

with HandLandmarker.create_from_options(options) as landmarker:

    while True:
        success, frame = cap.read()

        if not success:
            print("Could not read webcam frame.")
            break

        # Mirror webcam view
        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = time.monotonic_ns() // 1_000_000

        result = landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )

        current_time = time.monotonic()

        # Update detected hands
        if result.hand_landmarks:

            for i, detected_hand in enumerate(result.hand_landmarks):

                label = result.handedness[i][0].category_name

                if label not in hands:
                    continue

                new_landmarks = np.array([
                    [lm.x, lm.y, lm.z]
                    for lm in detected_hand
                ], dtype=np.float32)

                previous = hands[label]["landmarks"]

                # Exponential moving average smoothing
                if previous is None:
                    smoothed = new_landmarks
                else:
                    smoothed = (
                        SMOOTHING * new_landmarks
                        + (1 - SMOOTHING) * previous
                    )

                hands[label]["landmarks"] = smoothed
                hands[label]["last_seen"] = current_time

        # Draw both hands, including temporarily retained ones
        for label, hand in hands.items():

            landmarks = hand["landmarks"]
            age = current_time - hand["last_seen"]

            if landmarks is not None and age <= RETENTION_TIME:

                draw_hand(frame, landmarks)

                if age > 0.1:
                    status = "retained"
                else:
                    status = "detected"

                cv2.putText(
                    frame,
                    f"{label}: {status}",
                    (20, 35 if label == "Left" else 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

            else:
                hand["landmarks"] = None

                cv2.putText(
                    frame,
                    f"{label}: not detected",
                    (20, 35 if label == "Left" else 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

        cv2.imshow("SignBridge - Stable Hand Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
