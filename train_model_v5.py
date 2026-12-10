import os
import re
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Input, Conv1D, BatchNormalization, Activation, SpatialDropout1D,
    Bidirectional, GRU, Dropout, GlobalAveragePooling1D, GlobalMaxPooling1D,
    Concatenate, Dense
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Paths (V4 data and previous models stay untouched)
V4_DATA_DIR = "model_data_v4"
LABELS_CSV = "processed_data_v2/test/labels.csv"
SAVE_DIR = "trained_model_v5"
os.makedirs(SAVE_DIR, exist_ok=True)

PRESENCE_INDICES = (66, 133)


def augment_sequence(seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Apply mild temporal speed-warping + small Gaussian jitter to a (30, 137) V4 sequence.
    Preserves zero-filled missing entries and binary hand-presence flags.
    """
    T, F = seq.shape

    # 1. Mild temporal crop/stretch (keep 80% to 100% of timeline, resample to 30 frames)
    crop_len = rng.integers(24, T + 1)
    start = rng.integers(0, T - crop_len + 1)
    src_idx = np.linspace(start, start + crop_len - 1, T)

    warped = np.empty_like(seq)
    base_idx = np.arange(T)
    for f in range(F):
        warped[:, f] = np.interp(src_idx, base_idx, seq[:, f])

    # Keep presence flags strictly binary
    for p_idx in PRESENCE_INDICES:
        warped[:, p_idx] = (warped[:, p_idx] >= 0.5).astype(np.float32)

    # 2. Small Gaussian jitter on non-zero continuous features only
    noise = rng.normal(0.0, 0.025, size=warped.shape).astype(np.float32)
    mask = warped != 0.0
    for p_idx in PRESENCE_INDICES:
        mask[:, p_idx] = False
    warped = np.where(mask, warped + noise, warped)

    return warped


def build_augmented_train(X: np.ndarray, y: np.ndarray, copies: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Keep all original training clips + add `copies` augmented variations per clip."""
    rng = np.random.default_rng(SEED)
    X_list = [X]
    y_list = [y]

    for _ in range(copies):
        aug_X = np.stack([augment_sequence(seq, rng) for seq in X], axis=0)
        X_list.append(aug_X)
        y_list.append(y)

    X_out = np.concatenate(X_list, axis=0)
    y_out = np.concatenate(y_list, axis=0)

    perm = rng.permutation(len(X_out))
    return X_out[perm], y_out[perm]


def build_v5_model(num_classes: int) -> Model:
    inputs = Input(shape=(30, 137))

    # Local 3-frame motion stem
    x = Conv1D(64, kernel_size=3, padding="same", use_bias=False)(inputs)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = SpatialDropout1D(0.2)(x)

    # Bidirectional temporal encoder
    x = Bidirectional(GRU(64, return_sequences=True))(x)
    x = Dropout(0.3)(x)

    # Global average + max pooling across all 30 frames
    avg_pool = GlobalAveragePooling1D()(x)
    max_pool = GlobalMaxPooling1D()(x)
    x = Concatenate()([avg_pool, max_pool])

    x = Dense(64, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    return Model(inputs, outputs)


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
    X_train = np.load(os.path.join(V4_DATA_DIR, "X_train.npy"))
    y_train = np.load(os.path.join(V4_DATA_DIR, "y_train.npy"))
    X_val = np.load(os.path.join(V4_DATA_DIR, "X_validation.npy"))
    y_val = np.load(os.path.join(V4_DATA_DIR, "y_validation.npy"))
    X_test = np.load(os.path.join(V4_DATA_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(V4_DATA_DIR, "y_test.npy"))

    num_classes = len(np.unique(y_train))

    # Augment ONLY training data (540 -> 2,160)
    X_train_aug, y_train_aug = build_augmented_train(X_train, y_train, copies=3)
    print(f"V5 Train: {X_train_aug.shape} | Val: {X_val.shape} | Test: {X_test.shape}")

    # One-hot labels so we can use label_smoothing=0.1
    y_train_oh = to_categorical(y_train_aug, num_classes)
    y_val_oh = to_categorical(y_val, num_classes)

    model = build_v5_model(num_classes)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"],
    )

    best_model_path = os.path.join(SAVE_DIR, "best_model.keras")
    callbacks = [
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6, min_lr=1e-5, verbose=1),
        EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
        ModelCheckpoint(best_model_path, monitor="val_loss", save_best_only=True),
    ]

    history = model.fit(
        X_train_aug,
        y_train_oh,
        validation_data=(X_val, y_val_oh),
        epochs=100,
        batch_size=32,
        callbacks=callbacks,
        verbose=1,
    )

    np.save(os.path.join(SAVE_DIR, "training_history.npy"), history.history)

    # Evaluate best checkpoint (Top-1 and Top-2)
    best_model = tf.keras.models.load_model(best_model_path)
    probs = best_model.predict(X_test, verbose=0)
    preds = np.argmax(probs, axis=1)
    top2 = np.argsort(probs, axis=1)[:, -2:]
    top2_hits = sum(y_test[i] in top2[i] for i in range(len(y_test)))

    overall_correct = int(np.sum(preds == y_test))
    print(f"\n=== V5 (CONV1D + BiGRU + POOLING + AUG + SMOOTHING) TEST RESULTS ===")
    print(f"Overall Top-1 Accuracy: {overall_correct} / {len(y_test)} ({overall_correct / len(y_test) * 100:.2f}%)")
    print(f"Overall Top-2 Accuracy: {top2_hits} / {len(y_test)} ({top2_hits / len(y_test) * 100:.2f}%)")

    signers = extract_signer_ids(LABELS_CSV)
    for signer in sorted(set(signers)):
        idx = [i for i, s in enumerate(signers) if s == signer]
        c = int(np.sum(preds[idx] == y_test[idx]))
        print(f"  {signer}: {c:2d} / {len(idx)} ({c / len(idx) * 100:5.2f}%)")


if __name__ == "__main__":
    main()