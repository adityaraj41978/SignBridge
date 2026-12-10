import os
import re
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, LSTM, Dropout, Dense
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Paths (existing datasets and models are untouched)
RAW_DATA_DIR = "model_data"
V4_DATA_DIR = "model_data_v4"
LABELS_CSV = "processed_data_v2/test/labels.csv"
SAVE_DIR = "trained_model_v4"

os.makedirs(V4_DATA_DIR, exist_ok=True)
os.makedirs(SAVE_DIR, exist_ok=True)


def mirror_raw_sequences(X: np.ndarray) -> np.ndarray:
    """Swap Slot 0 <-> Slot 1 and flip X (1.0 - x) for detected hands only."""
    arr = X.copy().reshape(-1, 30, 2, 21, 3)
    arr = arr[:, :, [1, 0], :, :]

    hand_present = np.any(arr != 0.0, axis=(3, 4))
    arr[:, :, :, :, 0] = np.where(hand_present[..., None], 1.0 - arr[:, :, :, :, 0], 0.0)
    return arr.reshape(-1, 30, 126)


def extract_v4_features(X_raw: np.ndarray) -> np.ndarray:
    """
    Convert raw (N, 30, 126) sequences into (N, 30, 137) features:
      Per hand (x2):
        - 60: palm-scaled wrist-relative landmarks (1..20)
        -  3: clip-centered, palm-scaled wrist position (trajectory)
        -  3: frame-to-frame wrist velocity
        -  1: hand presence flag (0 or 1)
      Shared:
        -  3: inter-hand wrist vector when both hands are present
    """
    seqs = X_raw.reshape(-1, 30, 2, 21, 3).astype(np.float32)
    N = seqs.shape[0]
    out = np.zeros((N, 30, 137), dtype=np.float32)

    for i in range(N):
        seq = seqs[i]  # (30, 2, 21, 3)
        present = np.any(seq != 0.0, axis=(2, 3))  # (30, 2)

        # Palm length: distance from wrist (0) to middle finger MCP (9)
        wrists = seq[:, :, 0, :]  # (30, 2, 3)
        palm_dist = np.linalg.norm(seq[:, :, 9, :] - wrists, axis=-1)  # (30, 2)

        valid_palms = palm_dist[present & (palm_dist > 1e-4)]
        clip_scale = float(np.median(valid_palms)) if len(valid_palms) > 0 else 0.1

        # Clip-level spatial anchor (mean wrist of all detected hands in the clip)
        if np.any(present):
            anchor = wrists[present].mean(axis=0)  # (3,)
        else:
            anchor = np.zeros(3, dtype=np.float32)

        # 1. Normalized wrist trajectory
        wrist_norm = np.zeros((30, 2, 3), dtype=np.float32)
        for t in range(30):
            for h in range(2):
                if present[t, h]:
                    wrist_norm[t, h] = np.clip((wrists[t, h] - anchor) / clip_scale, -10.0, 10.0)

        # 2. Wrist velocity (only between consecutive detected frames)
        wrist_vel = np.zeros((30, 2, 3), dtype=np.float32)
        for t in range(1, 30):
            for h in range(2):
                if present[t, h] and present[t - 1, h]:
                    wrist_vel[t, h] = np.clip(wrist_norm[t, h] - wrist_norm[t - 1, h], -5.0, 5.0)

        # 3. Palm-scaled hand shape (landmarks 1..20 relative to wrist)
        shape_norm = np.zeros((30, 2, 20, 3), dtype=np.float32)
        for t in range(30):
            for h in range(2):
                if present[t, h]:
                    scale = palm_dist[t, h] if palm_dist[t, h] > 1e-4 else clip_scale
                    rel = (seq[t, h, 1:, :] - seq[t, h, 0:1, :]) / scale
                    shape_norm[t, h] = np.clip(rel, -5.0, 5.0)

        # 4. Inter-hand vector when both hands are present
        inter_hand = np.zeros((30, 3), dtype=np.float32)
        for t in range(30):
            if present[t, 0] and present[t, 1]:
                inter_hand[t] = np.clip(wrist_norm[t, 1] - wrist_norm[t, 0], -10.0, 10.0)

        # Assemble 137-dim frame vector
        for t in range(30):
            h0 = np.concatenate([
                shape_norm[t, 0].reshape(-1),       # 60
                wrist_norm[t, 0],                   # 3
                wrist_vel[t, 0],                    # 3
                [float(present[t, 0])],             # 1
            ])
            h1 = np.concatenate([
                shape_norm[t, 1].reshape(-1),       # 60
                wrist_norm[t, 1],                   # 3
                wrist_vel[t, 1],                    # 3
                [float(present[t, 1])],             # 1
            ])
            out[i, t] = np.concatenate([h0, h1, inter_hand[t]])

    assert not np.isnan(out).any() and not np.isinf(out).any(), "NaN/Inf found in V4 features!"
    return out


def extract_signer_ids(csv_path: str) -> list[str]:
    df = pd.read_csv(csv_path)
    signers = []
    for _, row in df.iterrows():
        found = None
        for val in row.values:
            match = re.search(r"User\d+", str(val))
            if match:
                found = match.group(0)
                break
        if found is None:
            raise ValueError(f"Could not find 'UserXXX' in row: {row.to_dict()}")
        signers.append(found)
    return signers


def main():
    # 1. Load raw V1 splits
    X_train_raw = np.load(os.path.join(RAW_DATA_DIR, "X_train.npy"))
    y_train = np.load(os.path.join(RAW_DATA_DIR, "y_train.npy"))
    X_val_raw = np.load(os.path.join(RAW_DATA_DIR, "X_validation.npy"))
    y_val = np.load(os.path.join(RAW_DATA_DIR, "y_validation.npy"))
    X_test_raw = np.load(os.path.join(RAW_DATA_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(RAW_DATA_DIR, "y_test.npy"))

    # 2. Mirror raw training clips FIRST, then compute V4 features
    X_train_raw_aug = np.concatenate([X_train_raw, mirror_raw_sequences(X_train_raw)], axis=0)
    y_train_aug = np.concatenate([y_train, y_train], axis=0)

    print("Extracting V4 features (shape + trajectory + velocity + inter-hand)...")
    X_train_v4 = extract_v4_features(X_train_raw_aug)
    X_val_v4 = extract_v4_features(X_val_raw)
    X_test_v4 = extract_v4_features(X_test_raw)

    # Save V4 arrays separately for future experiments
    np.save(os.path.join(V4_DATA_DIR, "X_train.npy"), X_train_v4)
    np.save(os.path.join(V4_DATA_DIR, "y_train.npy"), y_train_aug)
    np.save(os.path.join(V4_DATA_DIR, "X_validation.npy"), X_val_v4)
    np.save(os.path.join(V4_DATA_DIR, "y_validation.npy"), y_val)
    np.save(os.path.join(V4_DATA_DIR, "X_test.npy"), X_test_v4)
    np.save(os.path.join(V4_DATA_DIR, "y_test.npy"), y_test)

    # Shuffle training set
    perm = np.random.permutation(len(X_train_v4))
    X_train_v4 = X_train_v4[perm]
    y_train_aug = y_train_aug[perm]

    print(f"V4 Train: {X_train_v4.shape} | Val: {X_val_v4.shape} | Test: {X_test_v4.shape}")

    # 3. Same LSTM architecture (controlled comparison against V1+Mirror)
    num_classes = len(np.unique(y_train))
    model = Sequential([
        Input(shape=(30, 137)),
        LSTM(128, return_sequences=True),
        Dropout(0.3),
        LSTM(64),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    best_model_path = os.path.join(SAVE_DIR, "best_model.keras")
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
        ModelCheckpoint(best_model_path, monitor="val_loss", save_best_only=True),
    ]

    history = model.fit(
        X_train_v4,
        y_train_aug,
        validation_data=(X_val_v4, y_val),
        epochs=100,
        batch_size=16,
        callbacks=callbacks,
        verbose=1,
    )

    np.save(os.path.join(SAVE_DIR, "training_history.npy"), history.history)

    # 4. Evaluate best checkpoint
    best_model = tf.keras.models.load_model(best_model_path)
    probs = best_model.predict(X_test_v4, verbose=0)
    preds = np.argmax(probs, axis=1)

    overall_correct = int(np.sum(preds == y_test))
    overall_acc = overall_correct / len(y_test) * 100
    print(f"\n=== V4 (SHAPE + TRAJECTORY + VELOCITY + MIRROR) TEST RESULTS ===")
    print(f"Overall Test Accuracy: {overall_correct} / {len(y_test)} ({overall_acc:.2f}%)")

    signers = extract_signer_ids(LABELS_CSV)
    for signer in sorted(set(signers)):
        idx = [i for i, s in enumerate(signers) if s == signer]
        c = int(np.sum(preds[idx] == y_test[idx]))
        print(f"  {signer}: {c:2d} / {len(idx)} ({c / len(idx) * 100:5.2f}%)")


if __name__ == "__main__":
    main()