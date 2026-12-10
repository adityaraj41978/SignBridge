from collections import deque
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

from isl_grammar import format_isl_sentence

# --- Configuration (V8 Hybrid Consensus + End-of-Sign for Moving Signs) ---
MODEL_PATH = "trained_model_v8/best_model_v8.keras"
CLASS_MAP_PATH = "trained_model_v8/class_mapping_v8.json"
PROTO_PATH = "trained_model_v8/personal_prototypes.npz"
HAND_TASK_PATH = "hand_landmarker.task"
POSE_TASK_PATH = "pose_landmarker_full.task"

WINDOW_SIZE = 36
MIN_WINDOW_FRAMES = 10
PREDICT_EVERY_N_FRAMES = 3
CONSENSUS_COUNT = 2
CONFIDENCE_THRESHOLD = 0.30
PROTO_SIM_THRESHOLD = 0.76
COOLDOWN_SECONDS = 0.9
END_SILENCE_SECONDS = 0.15
MIN_MOTION_ENERGY = 0.004       # Low enough for forward-moving signs like thankyou
ACTIVE_ZONE_MAX_Y = 0.85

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


def extract_v8_features(X_raw: np.ndarray) -> np.ndarray:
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


def extract_frame_45(hand_res, pose_res, ema_pose: np.ndarray | None) -> tuple[np.ndarray, bool, float, np.ndarray | None]:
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
        raw_pose = np.array([
            [plms[0].x, plms[0].y],
            [plms[11].x, plms[11].y],
            [plms[12].x, plms[12].y],
        ], dtype=np.float32)
        ema_pose = raw_pose if ema_pose is None else (0.7 * ema_pose + 0.3 * raw_pose)
        arr[42:45] = ema_pose
        sh_width = float(np.linalg.norm(arr[43] - arr[44]))
    elif ema_pose is not None:
        arr[42:45] = ema_pose
        sh_width = float(np.linalg.norm(arr[43] - arr[44]))

    return arr, hand_in_zone, sh_width, ema_pose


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


def resample_window_30(frames: list[np.ndarray]) -> np.ndarray | None:
    active = [i for i, f in enumerate(frames) if np.any(f[:42] != 0.0)]
    if len(active) < MIN_WINDOW_FRAMES:
        return None
    trimmed = frames[active[0]: active[-1] + 1]
    sample_idx = np.linspace(0, len(trimmed) - 1, 30).round().astype(int)
    return np.stack([trimmed[i] for i in sample_idx], axis=0)[None, ...]


def has_enough_motion(seq_raw: np.ndarray) -> bool:
    wrists_0 = seq_raw[0, :, 0, :]
    wrists_1 = seq_raw[0, :, 21, :]
    m0 = np.std(wrists_0[np.any(wrists_0 != 0.0, axis=-1)]) if np.any(wrists_0 != 0.0) else 0.0
    m1 = np.std(wrists_1[np.any(wrists_1 != 0.0, axis=-1)]) if np.any(wrists_1 != 0.0) else 0.0
    return max(float(m0), float(m1)) >= MIN_MOTION_ENERGY


def run_inference(dual_model, seq_raw, id_to_class, protos):
    seq_v8 = extract_v8_features(seq_raw)
    probs_b, emb_b = dual_model(seq_v8, training=False)
    probs = probs_b.numpy()[0]
    emb_raw = emb_b.numpy()[0]
    emb = emb_raw / (np.linalg.norm(emb_raw) + 1e-8)

    top2_idx = np.argsort(probs)[-2:][::-1]
    w1, p1 = id_to_class[int(top2_idx[0])], float(probs[top2_idx[0]])
    w2, p2 = id_to_class[int(top2_idx[1])], float(probs[top2_idx[1]])

    proto_word, proto_sim = None, 0.0
    if protos:
        proto_word, proto_sim = max(
            ((pw, float(np.dot(emb, pv))) for pw, pv in protos.items()),
            key=lambda x: x[1],
        )

    if proto_word and proto_sim >= PROTO_SIM_THRESHOLD and p1 < 0.85:
        return proto_word, proto_sim, f"Calib {proto_word} ({proto_sim*100:.0f}%)"
    if p1 >= CONFIDENCE_THRESHOLD:
        return w1, p1, f"{w1} ({p1*100:.0f}%) | 2: {w2} ({p2*100:.0f}%)"
    return None, p1, f"Signing... ({w1} {p1*100:.0f}%)"


def main():
    print("Loading V8 Hybrid Engine (Full Pose + Moving-Sign Support)...")
    id_to_class = load_id_to_class(CLASS_MAP_PATH)
    base_model = tf.keras.models.load_model(MODEL_PATH)
    dense_layers = [l for l in base_model.layers if isinstance(l, tf.keras.layers.Dense)]
    dual_model = tf.keras.Model(inputs=base_model.inputs, outputs=[base_model.output, dense_layers[-2].output])
    _ = dual_model(np.zeros((1, 30, 96), dtype=np.float32), training=False)

    protos = load_prototypes(PROTO_PATH)
    if protos:
        print(f"Loaded personal calibration for: {list(protos.keys())}")
    print("Controls: [Z] Undo | [C] Clear | [S] Speak & Refresh | [Q] Quit\n")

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

    window_buf: deque[np.ndarray] = deque(maxlen=WINDOW_SIZE)
    vote_history: deque[str] = deque(maxlen=CONSENSUS_COUNT)
    frame_counter = 0
    last_hand_time = 0.0
    cooldown_until = 0.0
    ema_pose = None

    glosses: list[str] = []
    english_sentence = ""
    live_candidate_text = "Raise hand(s) and perform a sign..."
    tts_proc: subprocess.Popen | None = None

    start_time = time.time()
    last_ts_ms = -1

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ts_ms = max(last_ts_ms + 1, int((time.time() - start_time) * 1000))
            last_ts_ms = ts_ms

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            hand_res = hand_landmarker.detect_for_video(mp_image, ts_ms)
            pose_res = pose_landmarker.detect_for_video(mp_image, ts_ms)

            draw_overlay(frame, hand_res, pose_res)
            display_frame = cv2.flip(frame, 1)

            frame_arr, hand_in_zone, sh_width, ema_pose = extract_frame_45(hand_res, pose_res, ema_pose)
            now = time.time()

            confirmed_word = None

            if hand_in_zone:
                last_hand_time = now
                window_buf.append(frame_arr)
                frame_counter += 1

                if now >= cooldown_until and len(window_buf) >= MIN_WINDOW_FRAMES and (frame_counter % PREDICT_EVERY_N_FRAMES == 0):
                    seq_raw = resample_window_30(list(window_buf))
                    if seq_raw is not None and has_enough_motion(seq_raw):
                        cand, _, label_txt = run_inference(dual_model, seq_raw, id_to_class, protos)
                        live_candidate_text = label_txt
                        if cand:
                            vote_history.append(cand)
                            if len(vote_history) == CONSENSUS_COUNT and len(set(vote_history)) == 1:
                                confirmed_word = cand
                        else:
                            vote_history.clear()
            elif len(window_buf) > 0:
                if now >= cooldown_until and (now - last_hand_time) >= END_SILENCE_SECONDS:
                    seq_raw = resample_window_30(list(window_buf))
                    if seq_raw is not None and has_enough_motion(seq_raw):
                        cand, _, label_txt = run_inference(dual_model, seq_raw, id_to_class, protos)
                        live_candidate_text = label_txt
                        if cand:
                            confirmed_word = cand
                    window_buf.clear()
                    vote_history.clear()

            if confirmed_word:
                glosses.append(confirmed_word)
                english_sentence = format_isl_sentence(glosses)
                tts_proc = speak_async(confirmed_word, tts_proc)
                live_candidate_text = f"CONFIRMED: {confirmed_word.upper()}"
                print(f"[CONFIRMED] '{confirmed_word}' -> '{english_sentence}'")
                window_buf.clear()
                vote_history.clear()
                cooldown_until = now + COOLDOWN_SECONDS

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("z"), ord("Z")) and glosses:
                glosses.pop()
                english_sentence = format_isl_sentence(glosses)
                live_candidate_text = "Removed last word."
            elif key in (ord("c"), ord("C")):
                glosses.clear()
                english_sentence = ""
                live_candidate_text = "Sentence cleared."
            elif key in (ord("s"), ord("S")) and english_sentence:
                spoken = english_sentence
                tts_proc = speak_async(spoken, tts_proc)
                glosses.clear()
                english_sentence = ""
                window_buf.clear()
                vote_history.clear()
                live_candidate_text = f"Spoke: {spoken}"
            elif key in (ord("q"), ord("Q"), 27):
                break

            # --- HUD ---
            h, w, _ = display_frame.shape
            cv2.rectangle(display_frame, (0, 0), (w, 80), (20, 20, 20), -1)
            in_cooldown = now < cooldown_until
            status_label = "COOLDOWN" if in_cooldown else (f"LISTENING ({len(window_buf)}/{WINDOW_SIZE})" if hand_in_zone else "READY")
            status_color = (180, 180, 180) if in_cooldown else ((0, 200, 255) if hand_in_zone else (120, 230, 120))
            framing_msg = "FRAMING OK" if 0.12 <= sh_width <= 0.48 else ("SIT BACK SLIGHTLY" if sh_width > 0.48 else "SHOW SHOULDERS")
            framing_col = (120, 230, 120) if framing_msg == "FRAMING OK" else (0, 140, 255)

            cv2.putText(display_frame, status_label, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
            cv2.putText(display_frame, framing_msg, (w - 260, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, framing_col, 2)
            cv2.putText(display_frame, live_candidate_text, (16, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

            cv2.rectangle(display_frame, (0, h - 100), (w, h), (20, 20, 20), -1)
            raw_str = " ".join(glosses[-8:]) if glosses else "(none)"
            eng_str = english_sentence if english_sentence else "(sign moving or steady signs — auto-locks cleanly)"
            cv2.putText(display_frame, f"ISL Signs: {raw_str}", (16, h - 72), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
            cv2.putText(display_frame, f"English:   {eng_str}", (16, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 230, 120), 2)
            cv2.putText(display_frame, "[Z] Undo | [C] Clear | [S] Speak & Refresh | [Q] Quit",
                        (16, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

            cv2.imshow("SignBridge — Live ISL (V8 Hybrid)", display_frame)
    finally:
        cap.release()
        hand_landmarker.close()
        pose_landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()