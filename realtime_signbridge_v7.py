import json
import os
import subprocess
import time
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- Configuration (V7: 83 conversational ISL words + Pose Anchor + Fast Inference) ---
MODEL_PATH = "trained_model_v7/best_model_v7.keras"
CLASS_MAP_PATH = "trained_model_v7/class_mapping_v7.json"
PROTO_PATH = "trained_model_v7/personal_prototypes.npz"
HAND_TASK_PATH = "hand_landmarker.task"
POSE_TASK_PATH = "pose_landmarker_lite.task"

CONFIDENCE_THRESHOLD = 0.35
PROTO_SIM_THRESHOLD = 0.76
MIN_ACTIVE_FRAMES = 7
MAX_RECORD_FRAMES = 42          # ~1.3s max window (snappier response)
END_SILENCE_SECONDS = 0.15      # Triggers 0.15s after lowering hands
ACTIVE_ZONE_MAX_Y = 0.85        # Ignore hands resting near keyboard/lap (bottom 15%)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def load_id_to_class(path: str) -> dict[int, str]:
    with open(path, "r") as f:
        mapping = json.load(f)
    first_val = next(iter(mapping.values()))
    if isinstance(first_val, int):
        return {v: k for k, v in mapping.items()}
    return {int(k): v for k, v in mapping.items()}


def load_prototypes(path: str) -> dict[str, np.ndarray]:
    if not os.path.exists(path):
        return {}
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def speak_async(text: str, current_proc: subprocess.Popen | None) -> subprocess.Popen | None:
    if current_proc is not None and current_proc.poll() is None:
        current_proc.terminate()
    try:
        return subprocess.Popen(["say", text])
    except FileNotFoundError:
        print(f"[TTS unavailable] {text}")
        return None


def extract_v7_features(X_raw: np.ndarray) -> np.ndarray:
    """Exact same 96-feature 2D body-anchored extractor used in Kaggle V7 training."""
    N = X_raw.shape[0]
    out = np.zeros((N, 30, 96), dtype=np.float32)

    for i in range(N):
        seq = X_raw[i]
        hands = [seq[:, 0:21, :], seq[:, 21:42, :]]
        nose = seq[:, 42, :]
        lsh = seq[:, 43, :]
        rsh = seq[:, 44, :]

        lsh_ok = np.any(lsh != 0.0, axis=-1)
        rsh_ok = np.any(rsh != 0.0, axis=-1)
        nose_ok = np.any(nose != 0.0, axis=-1)
        both_sh = lsh_ok & rsh_ok

        if np.any(both_sh):
            sw_vals = np.linalg.norm(lsh[both_sh] - rsh[both_sh], axis=-1)
            sw_vals = sw_vals[sw_vals > 1e-3]
            body_scale = float(np.median(sw_vals)) if len(sw_vals) > 0 else 0.25
        else:
            body_scale = 0.25

        sh_mid = np.zeros((30, 2), dtype=np.float32)
        nose_anc = np.zeros((30, 2), dtype=np.float32)
        for t in range(30):
            if both_sh[t]:
                sh_mid[t] = 0.5 * (lsh[t] + rsh[t])
            elif nose_ok[t]:
                sh_mid[t] = nose[t] + np.array([0.0, body_scale * 0.9], dtype=np.float32)
            else:
                sh_mid[t] = np.array([0.5, 0.55], dtype=np.float32)

            if nose_ok[t]:
                nose_anc[t] = nose[t]
            else:
                nose_anc[t] = sh_mid[t] - np.array([0.0, body_scale * 0.9], dtype=np.float32)

        body_wrists = np.zeros((30, 2, 2), dtype=np.float32)
        hand_pres = np.zeros((30, 2), dtype=bool)
        hand_feats = np.zeros((30, 2, 47), dtype=np.float32)

        for h in range(2):
            hd = hands[h]
            pres = np.any(hd != 0.0, axis=(1, 2))
            hand_pres[:, h] = pres
            wrists = hd[:, 0, :]
            palm = np.linalg.norm(hd[:, 9, :] - wrists, axis=-1)
            valid_p = palm[pres & (palm > 1e-4)]
            med_palm = float(np.median(valid_p)) if len(valid_p) > 0 else body_scale * 0.25

            for t in range(30):
                if not pres[t]:
                    continue
                p_scale = palm[t] if palm[t] > 1e-4 else med_palm
                shape = np.clip((hd[t, 1:, :] - wrists[t:t+1, :]) / p_scale, -5.0, 5.0).reshape(-1)
                bw = np.clip((wrists[t] - sh_mid[t]) / body_scale, -4.0, 4.0)
                nw = np.clip((wrists[t] - nose_anc[t]) / body_scale, -4.0, 4.0)
                body_wrists[t, h] = bw
                vel = np.clip(bw - body_wrists[t - 1, h], -3.0, 3.0) if (t > 0 and pres[t - 1]) else np.zeros(2, dtype=np.float32)
                hand_feats[t, h] = np.concatenate([shape, bw, nw, vel, [1.0]])

        inter = np.zeros((30, 2), dtype=np.float32)
        for t in range(30):
            if hand_pres[t, 0] and hand_pres[t, 1]:
                inter[t] = np.clip(body_wrists[t, 1] - body_wrists[t, 0], -4.0, 4.0)

        out[i] = np.concatenate([hand_feats[:, 0, :], hand_feats[:, 1, :], inter], axis=-1)

    return out


def extract_frame_45(hand_res, pose_res) -> tuple[np.ndarray, bool, float]:
    arr = np.zeros((45, 2), dtype=np.float32)
    hand_in_zone = False
    sh_width = 0.0

    if hand_res.hand_landmarks:
        used = set()
        for i, lms in enumerate(hand_res.hand_landmarks):
            slot = 0
            if hand_res.handedness and i < len(hand_res.handedness):
                label = hand_res.handedness[i][0].category_name.lower()
                slot = 0 if "left" in label else 1
            if slot in used:
                slot = 1 - slot
            used.add(slot)
            offset = 0 if slot == 0 else 21
            for j, lm in enumerate(lms):
                arr[offset + j] = [lm.x, lm.y]
            if lms[0].y <= ACTIVE_ZONE_MAX_Y:
                hand_in_zone = True

    if pose_res.pose_landmarks:
        plms = pose_res.pose_landmarks[0]
        arr[42] = [plms[0].x, plms[0].y]
        arr[43] = [plms[11].x, plms[11].y]
        arr[44] = [plms[12].x, plms[12].y]
        sh_width = float(np.linalg.norm(arr[43] - arr[44]))

    return arr, hand_in_zone, sh_width


def draw_overlay(frame: np.ndarray, hand_res, pose_res):
    h, w, _ = frame.shape
    if pose_res.pose_landmarks:
        plms = pose_res.pose_landmarks[0]
        nose_pt = (int(plms[0].x * w), int(plms[0].y * h))
        lsh_pt = (int(plms[11].x * w), int(plms[11].y * h))
        rsh_pt = (int(plms[12].x * w), int(plms[12].y * h))
        cv2.line(frame, lsh_pt, rsh_pt, (255, 220, 0), 2)
        for pt in (nose_pt, lsh_pt, rsh_pt):
            cv2.circle(frame, pt, 6, (255, 220, 0), -1)

    if hand_res.hand_landmarks:
        for lms in hand_res.hand_landmarks:
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in lms]
            for a, b in HAND_CONNECTIONS:
                cv2.line(frame, pts[a], pts[b], (80, 220, 120), 2)
            for x, y in pts:
                cv2.circle(frame, (x, y), 4, (255, 255, 255), -1)


def resample_to_30(frames: list[np.ndarray]) -> np.ndarray | None:
    active_idx = [i for i, f in enumerate(frames) if np.any(f[:42] != 0.0)]
    if len(active_idx) < MIN_ACTIVE_FRAMES:
        return None
    trimmed = frames[active_idx[0]: active_idx[-1] + 1]
    sample_idx = np.linspace(0, len(trimmed) - 1, 30).round().astype(int)
    return np.stack([trimmed[i] for i in sample_idx], axis=0)[None, ...]


def main():
    print("Loading V7 model (83 conversational ISL words + Pose Anchor)...")
    id_to_class = load_id_to_class(CLASS_MAP_PATH)
    base_model = tf.keras.models.load_model(MODEL_PATH)
    dense_layers = [l for l in base_model.layers if isinstance(l, tf.keras.layers.Dense)]
    dual_model = tf.keras.Model(inputs=base_model.inputs, outputs=[base_model.output, dense_layers[-2].output])

    # Warm up TensorFlow graph so the very first sign has zero lag
    _ = dual_model(np.zeros((1, 30, 96), dtype=np.float32), training=False)

    protos = load_prototypes(PROTO_PATH)
    if protos:
        print(f"Loaded personal calibration for: {list(protos.keys())}")
    print("Controls: [SPACE] Predict now | [C] Clear | [S] Speak all | [Q] Quit\n")

    hand_landmarker = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=HAND_TASK_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    )
    pose_landmarker = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=POSE_TASK_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    recording = False
    recorded_frames: list[np.ndarray] = []
    last_hand_time = 0.0
    sentence: list[str] = []
    last_prediction_text = "Keep shoulders visible & raise hand(s) to sign..."
    tts_proc: subprocess.Popen | None = None

    start_time = time.time()
    last_ts_ms = -1

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ts_ms = int((time.time() - start_time) * 1000)
            if ts_ms <= last_ts_ms:
                ts_ms = last_ts_ms + 1
            last_ts_ms = ts_ms

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            hand_res = hand_landmarker.detect_for_video(mp_image, ts_ms)
            pose_res = pose_landmarker.detect_for_video(mp_image, ts_ms)

            draw_overlay(frame, hand_res, pose_res)
            display_frame = cv2.flip(frame, 1)

            frame_arr, detected, sh_width = extract_frame_45(hand_res, pose_res)
            now = time.time()

            trigger_predict = False
            if detected:
                if not recording:
                    recording = True
                    recorded_frames = []
                recorded_frames.append(frame_arr)
                last_hand_time = now
                if len(recorded_frames) >= MAX_RECORD_FRAMES:
                    trigger_predict = True
            elif recording:
                recorded_frames.append(frame_arr)
                if (now - last_hand_time) >= END_SILENCE_SECONDS:
                    trigger_predict = True

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") and recording:
                trigger_predict = True
            elif key in (ord("c"), ord("C")):
                sentence.clear()
                last_prediction_text = "Sentence cleared."
            elif key in (ord("s"), ord("S")) and sentence:
                tts_proc = speak_async(" ".join(sentence), tts_proc)
            elif key in (ord("q"), ord("Q"), 27):
                break

            if trigger_predict:
                seq_raw = resample_to_30(recorded_frames)
                recording = False
                recorded_frames = []

                if seq_raw is not None:
                    seq_v7 = extract_v7_features(seq_raw)
                    probs_b, emb_b = dual_model(seq_v7, training=False)
                    probs = probs_b.numpy()[0]
                    emb_raw = emb_b.numpy()[0]
                    emb = emb_raw / (np.linalg.norm(emb_raw) + 1e-8)

                    top3_idx = np.argsort(probs)[-3:][::-1]
                    w1, p1 = id_to_class[int(top3_idx[0])], float(probs[top3_idx[0]])
                    w2, p2 = id_to_class[int(top3_idx[1])], float(probs[top3_idx[1]])
                    w3, p3 = id_to_class[int(top3_idx[2])], float(probs[top3_idx[2]])

                    proto_word, proto_sim = None, 0.0
                    if protos:
                        proto_word, proto_sim = max(
                            ((pw, float(np.dot(emb, pv))) for pw, pv in protos.items()),
                            key=lambda x: x[1],
                        )

                    print(f"[PRED] {w1}({p1*100:.0f}%) | {w2}({p2*100:.0f}%) | {w3}({p3*100:.0f}%)"
                          + (f"  [PROTO] {proto_word}={proto_sim:.2f}" if proto_word else ""))

                    if proto_word and proto_sim >= PROTO_SIM_THRESHOLD and p1 < 0.85:
                        sentence.append(proto_word)
                        last_prediction_text = f"{proto_word.upper()} (Calibrated {proto_sim*100:.0f}%)"
                        tts_proc = speak_async(proto_word, tts_proc)
                    elif p1 >= CONFIDENCE_THRESHOLD:
                        sentence.append(w1)
                        last_prediction_text = f"{w1.upper()} ({p1*100:.0f}%) | 2: {w2} ({p2*100:.0f}%) | 3: {w3} ({p3*100:.0f}%)"
                        tts_proc = speak_async(w1, tts_proc)
                    else:
                        last_prediction_text = f"Low conf: {w1} ({p1*100:.0f}%) / {w2} ({p2*100:.0f}%) / {w3} ({p3*100:.0f}%)"

            # --- HUD ---
            h, w, _ = display_frame.shape
            cv2.rectangle(display_frame, (0, 0), (w, 80), (20, 20, 20), -1)
            status_color = (0, 200, 255) if recording else (120, 230, 120)
            status_label = f"RECORDING ({len(recorded_frames)} frames)" if recording else "READY"
            framing_msg = "FRAMING OK" if 0.12 <= sh_width <= 0.48 else ("SIT BACK SLIGHTLY" if sh_width > 0.48 else "SHOW SHOULDERS")
            framing_col = (120, 230, 120) if framing_msg == "FRAMING OK" else (0, 140, 255)

            cv2.putText(display_frame, status_label, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
            cv2.putText(display_frame, framing_msg, (w - 260, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, framing_col, 2)
            cv2.putText(display_frame, last_prediction_text, (16, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

            cv2.rectangle(display_frame, (0, h - 75), (w, h), (20, 20, 20), -1)
            sentence_str = " ".join(sentence[-8:]) if sentence else "(no words yet)"
            cv2.putText(display_frame, f"Text: {sentence_str}", (16, h - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 230, 120), 2)
            cv2.putText(display_frame, "[SPACE] Predict | [C] Clear | [S] Speak All | [Q] Quit",
                        (16, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

            cv2.imshow("SignBridge — Live ISL (V7 - 83 words + Pose)", display_frame)
    finally:
        cap.release()
        hand_landmarker.close()
        pose_landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()