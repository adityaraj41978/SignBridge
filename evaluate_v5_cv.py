import json
import os
import re
from collections import Counter
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

from train_model_v4 import mirror_raw_sequences, extract_v4_features
from train_model_v5 import build_augmented_train, build_v5_model

SEED = 42
RAW_DATA_DIR = "model_data"
CLASS_MAP_PATH = "model_data_v3/class_mapping.json"
SPLITS = [
    ("train", "X_train.npy", "y_train.npy", "processed_data_v2/train/labels.csv"),
    ("validation", "X_validation.npy", "y_validation.npy", "processed_data_v2/validation/labels.csv"),
    ("test", "X_test.npy", "y_test.npy", "processed_data_v2/test/labels.csv"),
]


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


def load_id_to_class(path: str) -> dict[int, str]:
    with open(path, "r") as f:
        mapping = json.load(f)
    first_val = next(iter(mapping.values()))
    if isinstance(first_val, int):
        return {v: k for k, v in mapping.items()}
    return {int(k): v for k, v in mapping.items()}


def main():
    # 1. Combine all 405 raw clips + signer IDs for strict 5-fold signer-grouped CV
    X_parts, y_parts, signer_parts = [], [], []
    for _, x_file, y_file, csv_path in SPLITS:
        X_parts.append(np.load(os.path.join(RAW_DATA_DIR, x_file)))
        y_parts.append(np.load(os.path.join(RAW_DATA_DIR, y_file)))
        signer_parts.extend(extract_signer_ids(csv_path))

    X_all = np.concatenate(X_parts, axis=0)
    y_all = np.concatenate(y_parts, axis=0)
    signers_all = np.array(signer_parts)

    unique_signers = sorted(set(signers_all))
    assert len(unique_signers) == 15, f"Expected 15 signers, found {len(unique_signers)}"
    num_classes = len(np.unique(y_all))
    id_to_class = load_id_to_class(CLASS_MAP_PATH)

    # 5 folds of 3 test signers each (every signer tested exactly once, strictly unseen)
    folds = [unique_signers[i:i + 3] for i in range(0, 15, 3)]

    oof_probs = np.zeros((len(y_all), num_classes), dtype=np.float32)

    print("Running 5-fold signer-grouped cross-validation (15 signers, 405 videos)...\n")

    for fold_idx, test_signers in enumerate(folds):
        tf.keras.backend.clear_session()
        np.random.seed(SEED + fold_idx)
        tf.random.set_seed(SEED + fold_idx)

        # Pick 2 validation signers from the next fold (strictly disjoint from train & test)
        val_signers = folds[(fold_idx + 1) % 5][:2]
        train_signers = [s for s in unique_signers if s not in test_signers and s not in val_signers]

        train_mask = np.isin(signers_all, train_signers)
        val_mask = np.isin(signers_all, val_signers)
        test_mask = np.isin(signers_all, test_signers)

        # Mirror raw train clips FIRST -> V4 features -> 3x temporal/jitter augmentation
        X_tr_raw = X_all[train_mask]
        y_tr = y_all[train_mask]
        X_tr_raw_aug = np.concatenate([X_tr_raw, mirror_raw_sequences(X_tr_raw)], axis=0)
        y_tr_mirror = np.concatenate([y_tr, y_tr], axis=0)

        X_tr_v4 = extract_v4_features(X_tr_raw_aug)
        X_val_v4 = extract_v4_features(X_all[val_mask])
        X_te_v4 = extract_v4_features(X_all[test_mask])

        X_tr_final, y_tr_final = build_augmented_train(X_tr_v4, y_tr_mirror, copies=3)

        model = build_v5_model(num_classes)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
            metrics=["accuracy"],
        )

        callbacks = [
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6, min_lr=1e-5, verbose=0),
            EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
        ]

        model.fit(
            X_tr_final,
            to_categorical(y_tr_final, num_classes),
            validation_data=(X_val_v4, to_categorical(y_all[val_mask], num_classes)),
            epochs=100,
            batch_size=32,
            callbacks=callbacks,
            verbose=0,
        )

        probs = model.predict(X_te_v4, verbose=0)
        oof_probs[test_mask] = probs

        preds = np.argmax(probs, axis=1)
        y_te = y_all[test_mask]
        top1 = np.mean(preds == y_te) * 100
        top2 = np.mean([y_te[i] in np.argsort(probs[i])[-2:] for i in range(len(y_te))]) * 100
        print(f"Fold {fold_idx + 1} (Test={test_signers}): Top-1 = {top1:5.2f}% | Top-2 = {top2:5.2f}%")

    # Overall 15-signer out-of-fold summary
    oof_preds = np.argmax(oof_probs, axis=1)
    overall_top1 = np.mean(oof_preds == y_all) * 100
    overall_top2 = np.mean([y_all[i] in np.argsort(oof_probs[i])[-2:] for i in range(len(y_all))]) * 100

    print("\n=== 15-SIGNER OUT-OF-FOLD BENCHMARK (405 VIDEOS) ===")
    print(f"Overall Top-1 Accuracy: {int(np.sum(oof_preds == y_all))} / {len(y_all)} ({overall_top1:.2f}%)")
    print(f"Overall Top-2 Accuracy: {sum(y_all[i] in np.argsort(oof_probs[i])[-2:] for i in range(len(y_all)))} / {len(y_all)} ({overall_top2:.2f}%)")

    print("\nPer-signer Top-1 Accuracy:")
    for s in unique_signers:
        m = signers_all == s
        c = int(np.sum(oof_preds[m] == y_all[m]))
        print(f"  {s}: {c:2d} / {int(m.sum())} ({c / m.sum() * 100:5.2f}%)")

    confusions = Counter()
    for i in range(len(y_all)):
        if oof_preds[i] != y_all[i]:
            confusions[(id_to_class[int(y_all[i])], id_to_class[int(oof_preds[i])])] += 1

    print("\nTop 8 Repeated Confusions Across All 15 Signers:")
    for (t, p), cnt in confusions.most_common(8):
        print(f"  {t:<14} -> {p:<14} ({cnt}x)")


if __name__ == "__main__":
    main()