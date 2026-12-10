import os
import re
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, Masking, LSTM, Dropout, Dense
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# Reproducibility
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Paths (existing datasets and models are never overwritten)
DATA_DIR = "model_data"
LABELS_CSV = "processed_data_v2/test/labels.csv"
SAVE_DIR = "trained_model_v1_mirror"
os.makedirs(SAVE_DIR, exist_ok=True)


def mirror_raw_sequences(X: np.ndarray) -> np.ndarray:
    """
    Create geometrically valid left<->right mirrored copies of raw MediaPipe sequences.
    1. Swap Slot 0 and Slot 1.
    2. Flip X-coordinates (1.0 - x) ONLY for detected hands; keep missing hands at 0.0.
    """
    arr = X.copy().reshape(-1, 30, 2, 21, 3)
    arr = arr[:, :, [1, 0], :, :]

    hand_present = np.any(arr != 0.0, axis=(3, 4))
    arr[:, :, :, :, 0] = np.where(hand_present[..., None], 1.0 - arr[:, :, :, :, 0], 0.0)

    return arr.reshape(-1, 30, 126)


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
    # 1. Load existing V1 dataset
    X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
    y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
    X_val = np.load(os.path.join(DATA_DIR, "X_validation.npy"))
    y_val = np.load(os.path.join(DATA_DIR, "y_validation.npy"))
    X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))

    # 2. Mirror-augment ONLY the training split (270 -> 540)
    X_train_mirrored = mirror_raw_sequences(X_train)
    X_train_aug = np.concatenate([X_train, X_train_mirrored], axis=0)
    y_train_aug = np.concatenate([y_train, y_train], axis=0)

    # Shuffle training data so batches mix original and mirrored signers
    perm = np.random.permutation(len(X_train_aug))
    X_train_aug = X_train_aug[perm]
    y_train_aug = y_train_aug[perm]

    print(f"Training set: {X_train.shape} -> {X_train_aug.shape} (mirror-augmented)")
    print(f"Validation set: {X_val.shape} (untouched)")
    print(f"Test set: {X_test.shape} (untouched)")

    # 3. Same V1 architecture (single-variable controlled experiment)
    num_classes = len(np.unique(y_train))
    model = Sequential([
        Input(shape=(30, 126)),
        Masking(mask_value=0.0),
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
        X_train_aug,
        y_train_aug,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=16,
        callbacks=callbacks,
        verbose=1,
    )

    np.save(os.path.join(SAVE_DIR, "training_history.npy"), history.history)

    # 4. Evaluate best checkpoint on untouched test set
    best_model = tf.keras.models.load_model(best_model_path)
    probs = best_model.predict(X_test, verbose=0)
    preds = np.argmax(probs, axis=1)

    overall_correct = int(np.sum(preds == y_test))
    overall_acc = overall_correct / len(y_test) * 100
    print(f"\n=== V1 + MIRROR AUGMENTATION TEST RESULTS ===")
    print(f"Overall Test Accuracy: {overall_correct} / {len(y_test)} ({overall_acc:.2f}%)")

    signers = extract_signer_ids(LABELS_CSV)
    for signer in sorted(set(signers)):
        idx = [i for i, s in enumerate(signers) if s == signer]
        c = int(np.sum(preds[idx] == y_test[idx]))
        print(f"  {signer}: {c:2d} / {len(idx)} ({c / len(idx) * 100:5.2f}%)")


if __name__ == "__main__":
    main()