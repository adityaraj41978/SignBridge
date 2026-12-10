import os
import time
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from realtime_signbridge_v7 import (
    MODEL_PATH, HAND_TASK_PATH, POSE_TASK_PATH,
    HAND_CONNECTIONS, extract_v7_features, extract_frame_45, draw_overlay, resample_to_30
)

PROTO_PATH = "trained_model_v7/personal_prototypes.npz"
CLIP_FRAMES = 38


def get_embed_model(model: tf.keras.Model) -> tf.keras.Model:
    dense_layers = [l for l in model.layers if isinstance(l, tf.keras.layers.Dense)]
    embed_layer = dense_layers[-2]
    return tf.keras.Model(inputs=model.inputs, outputs=embed_layer.output)


def main():
    word = input("Enter word to calibrate (e.g. hello, friend, i, you): ").strip().lower()
    if not word:
        return

    target_clips = 5
    model = tf.keras.models.load_model(MODEL_PATH)
    embed_model = get_embed_model(model)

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

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    state = "IDLE"
    countdown_end = 0.0
    frames_buf = []
    embeddings = []
    msg = "Press SPACE to record clip 1/5"
    start_time = time.time()
    last_ts = -1

    try:
        while len(embeddings) < target_clips:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ts = max(last_ts + 1, int((time.time() - start_time) * 1000))
            last_ts = ts

            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            h_res = hand_lm.detect_for_video(mp_img, ts)
            p_res = pose_lm.detect_for_video(mp_img, ts)

            draw_overlay(frame, h_res, p_res)
            disp = cv2.flip(frame, 1)
            arr, _, _ = extract_frame_45(h_res, p_res)
            now = time.time()

            if state == "COUNTDOWN":
                rem = countdown_end - now
                if rem <= 0:
                    state = "RECORDING"
                    frames_buf = []
                else:
                    msg = f"Get ready... {rem:.1f}s"
            elif state == "RECORDING":
                frames_buf.append(arr)
                msg = f"RECORDING '{word.upper()}' ({len(frames_buf)}/{CLIP_FRAMES})"
                if len(frames_buf) >= CLIP_FRAMES:
                    seq = resample_to_30(frames_buf)
                    state = "IDLE"
                    if seq is None:
                        msg = "Hand not detected — press SPACE to retry."
                    else:
                        feats = extract_v7_features(seq)
                        emb = embed_model.predict(feats, verbose=0)[0]
                        emb = emb / (np.linalg.norm(emb) + 1e-8)
                        embeddings.append(emb)
                        msg = f"Saved {len(embeddings)}/{target_clips}! Press SPACE for next."

            h, w, _ = disp.shape
            cv2.rectangle(disp, (0, 0), (w, 80), (20, 20, 20), -1)
            col = (0, 80, 255) if state == "RECORDING" else (120, 230, 120)
            cv2.putText(disp, f"CALIBRATE: {word.upper()} ({len(embeddings)}/{target_clips})", (16, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2)
            cv2.putText(disp, msg, (16, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.imshow("SignBridge — Personal Calibration", disp)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") and state == "IDLE":
                state = "COUNTDOWN"
                countdown_end = time.time() + 0.5
            elif key in (ord("q"), ord("Q"), 27):
                break
    finally:
        cap.release()
        hand_lm.close()
        pose_lm.close()
        cv2.destroyAllWindows()

    if embeddings:
        proto = np.mean(np.stack(embeddings, axis=0), axis=0)
        proto = proto / (np.linalg.norm(proto) + 1e-8)

        data = {}
        if os.path.exists(PROTO_PATH):
            with np.load(PROTO_PATH) as z:
                data = {k: z[k] for k in z.files}
        data[word] = proto.astype(np.float32)
        np.savez(PROTO_PATH, **data)
        print(f"Saved personal prototype for '{word}' to {PROTO_PATH} (total calibrated words: {list(data.keys())})")


if __name__ == "__main__":
    main()