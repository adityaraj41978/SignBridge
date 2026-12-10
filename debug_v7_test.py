import glob, json, os
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from realtime_signbridge_v7 import extract_v7_features

MODEL_PATH = "trained_model_v7/best_model_v7.keras"
CLASS_MAP_PATH = "trained_model_v7/class_mapping_v7.json"
HAND_TASK_PATH = "hand_landmarker.task"
POSE_TASK_PATH = "pose_landmarker_lite.task"

with open(CLASS_MAP_PATH) as f:
    m = json.load(f)
id_to_class = {v: k for k, v in m.items()} if isinstance(next(iter(m.values())), int) else {int(k): v for k, v in m.items()}
model = tf.keras.models.load_model(MODEL_PATH)

TEST_WORDS = [
    ("hello", "isl_dataset/hello/*INCLUDE*.mp4"),
    ("thankyou", "isl_dataset/thank_you/*INCLUDE*.mp4"),
    ("friend", "isl_dataset/friend/*INCLUDE*.mp4"),
    ("school", "isl_dataset/school/*INCLUDE*.mp4"),
]


def extract_video_v7(path: str, flip: bool, swap_slot: bool):
    hand_lm = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=HAND_TASK_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
        )
    )
    pose_lm = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=POSE_TASK_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
        )
    )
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
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        h_res = hand_lm.detect_for_video(mp_img, ts)
        p_res = pose_lm.detect_for_video(mp_img, ts)

        arr = np.zeros((45, 2), dtype=np.float32)
        if h_res.hand_landmarks:
            used = set()
            for i, lms in enumerate(h_res.hand_landmarks):
                label = h_res.handedness[i][0].category_name.lower() if h_res.handedness else "left"
                slot = (1 if "left" in label else 0) if swap_slot else (0 if "left" in label else 1)
                if slot in used:
                    slot = 1 - slot
                used.add(slot)
                off = 0 if slot == 0 else 21
                for j, lm in enumerate(lms):
                    arr[off + j] = [lm.x, lm.y]
        if p_res.pose_landmarks:
            plms = p_res.pose_landmarks[0]
            arr[42] = [plms[0].x, plms[0].y]
            arr[43] = [plms[11].x, plms[11].y]
            arr[44] = [plms[12].x, plms[12].y]
        frames.append(arr)
    cap.release()
    hand_lm.close()
    pose_lm.close()

    active = [i for i, f in enumerate(frames) if np.any(f[:42] != 0.0)]
    if len(active) < 8:
        return None
    trimmed = frames[active[0]: active[-1] + 1]
    idx = np.linspace(0, len(trimmed) - 1, 30).round().astype(int)
    return np.stack([trimmed[i] for i in idx], axis=0)[None, ...]


samples = []
for expected, pattern in TEST_WORDS:
    for vp in sorted(glob.glob(pattern))[:2]:
        samples.append((expected, vp))

for name, flip, swap in [
    ("Flipped   | Left=0, Right=1", True, False),
    ("Unflipped | Left=0, Right=1", False, False),
]:
    hits = 0
    details = []
    for expected, vp in samples:
        seq = extract_video_v7(vp, flip, swap)
        if seq is None:
            details.append(f"{expected}->NONE")
            continue
        probs = model.predict(extract_v7_features(seq), verbose=0)[0]
        top1 = int(np.argmax(probs))
        pred = id_to_class[top1]
        if pred == expected:
            hits += 1
        details.append(f"{expected}->{pred}({probs[top1]*100:.0f}%)")
    print(f"\n{name}  ==>  {hits}/{len(samples)} correct")
    for d in details:
        print("  ", d)