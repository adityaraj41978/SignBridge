import glob, json, os
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from train_model_v4 import extract_v4_features

MODEL_PATH = "trained_model_v6/best_model_v6.keras"
CLASS_MAP_PATH = "trained_model_v6/class_mapping_v6.json"
HAND_TASK_PATH = "hand_landmarker.task"

with open(CLASS_MAP_PATH) as f:
    m = json.load(f)
id_to_class = {v: k for k, v in m.items()} if isinstance(next(iter(m.values())), int) else {int(k): v for k, v in m.items()}
model = tf.keras.models.load_model(MODEL_PATH)

videos = sorted(glob.glob("isl_dataset/hello/*INCLUDE*.mp4"))[:5]
if not videos:
    videos = sorted(glob.glob("isl_dataset/hello/*.mp4"))[:5]
print(f"Testing {len(videos)} hello videos from isl_dataset/hello/...\n")


def extract_video(path: str, flip: bool, swap_slot: bool):
    base_options = python.BaseOptions(model_asset_path=HAND_TASK_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)
    cap = cv2.VideoCapture(path)
    frames = []
    ts = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if flip:
            frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ts += 33
        res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        hands = np.zeros((2, 21, 3), dtype=np.float32)
        if res.hand_landmarks:
            used = set()
            for i, lms in enumerate(res.hand_landmarks):
                label = res.handedness[i][0].category_name.lower() if res.handedness else "left"
                slot = (1 if "left" in label else 0) if swap_slot else (0 if "left" in label else 1)
                if slot in used:
                    slot = 1 - slot
                used.add(slot)
                for j, lm in enumerate(lms):
                    hands[slot, j] = [lm.x, lm.y, lm.z]
        frames.append(hands)
    cap.release()
    landmarker.close()

    active = [i for i, f in enumerate(frames) if np.any(f != 0.0)]
    if len(active) < 5:
        return None
    trimmed = frames[active[0]: active[-1] + 1]
    idx = np.linspace(0, len(trimmed) - 1, 30).round().astype(int)
    return np.stack([trimmed[i] for i in idx], axis=0).reshape(1, 30, 126)


configs = [
    ("Unflipped | Left=0, Right=1", False, False),
    ("Unflipped | Left=1, Right=0", False, True),
    ("Flipped   | Left=0, Right=1", True, False),
    ("Flipped   | Left=1, Right=0", True, True),
]

for name, flip, swap in configs:
    hits = 0
    preds_str = []
    for vp in videos:
        seq = extract_video(vp, flip, swap)
        if seq is None:
            preds_str.append("NONE")
            continue
        probs = model.predict(extract_v4_features(seq), verbose=0)[0]
        top1 = int(np.argmax(probs))
        w1 = id_to_class[top1]
        if w1 == "hello":
            hits += 1
        preds_str.append(f"{w1}({probs[top1]*100:.0f}%)")
    print(f"{name:<30} -> {hits}/{len(videos)} hello | {preds_str}")