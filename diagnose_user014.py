import json
import os
import re
import numpy as np
import pandas as pd
import tensorflow as tf

# --- Paths (read-only; nothing is modified or overwritten) ---
LABELS_CSV = "processed_data_v2/test/labels.csv"
CLASS_MAP_PATH = "model_data_v3/class_mapping.json"

V1_X_TEST = "model_data/X_test.npy"
V1_Y_TEST = "model_data/y_test.npy"
V1_MODEL = "trained_model/best_model.keras"

V3_X_TEST = "model_data_v3/X_test.npy"
V3_Y_TEST = "model_data_v3/y_test.npy"
V3_MODEL = "trained_model_v3/best_model.keras"


def extract_signer_ids(df: pd.DataFrame) -> list[str]:
    """Find 'UserXXX' in each row of labels.csv regardless of exact column name."""
    signers = []
    for _, row in df.iterrows():
        found = None
        for val in row.values:
            match = re.search(r"User\d+", str(val))
            if match:
                found = match.group(0)
                break
        if found is None:
            raise ValueError(
                f"Could not find a 'UserXXX' ID in row: {row.to_dict()}. "
                f"Columns found: {list(df.columns)}"
            )
        signers.append(found)
    return signers


def load_id_to_class(path: str) -> dict[int, str]:
    with open(path, "r") as f:
        mapping = json.load(f)
    # Handle either {class_name: idx} or {idx: class_name}
    first_val = next(iter(mapping.values()))
    if isinstance(first_val, int):
        return {v: k for k, v in mapping.items()}
    return {int(k): v for k, v in mapping.items()}


def transform_sequences(X: np.ndarray, swap_slots: bool, mirror_x: bool, is_wrist_relative: bool) -> np.ndarray:
    """
    Apply in-memory hand-slot swap and/or X-mirroring.
    X shape: (N, 30, 126) -> reshaped to (N, 30, 2, 21, 3).
    Zero-filled missing hands remain zero.
    """
    arr = X.copy().reshape(-1, 30, 2, 21, 3)

    if swap_slots:
        arr = arr[:, :, [1, 0], :, :]

    if mirror_x:
        # Mask of detected hands: shape (N, 30, 2)
        hand_present = np.any(arr != 0.0, axis=(3, 4))
        if is_wrist_relative:
            # Wrist is at (0, 0, 0), so mirroring X is simply negation
            arr[:, :, :, :, 0] = np.where(hand_present[..., None], -arr[:, :, :, :, 0], 0.0)
        else:
            # Raw MediaPipe image coordinates in [0, 1]
            arr[:, :, :, :, 0] = np.where(hand_present[..., None], 1.0 - arr[:, :, :, :, 0], 0.0)

    return arr.reshape(-1, 30, 126)


def audit_user014_per_sign(X_test: np.ndarray, y_test: np.ndarray, signers: list[str], id_to_class: dict[int, str]):
    print("\n=== 1. PER-SIGN HAND-SLOT AUDIT FOR USER014 ===")
    print(f"{'Sign':<20} {'Slot 0 %':>10} {'Slot 1 %':>10} {'Dominant Slot':>15}")
    print("-" * 60)

    reshaped = X_test.reshape(-1, 30, 2, 21, 3)
    slot0_dom = 0
    slot1_dom = 0
    both_or_tie = 0

    rows = []
    for i, signer in enumerate(signers):
        if signer != "User014":
            continue
        seq = reshaped[i]
        s0_pct = np.any(seq[:, 0] != 0.0, axis=(1, 2)).mean() * 100
        s1_pct = np.any(seq[:, 1] != 0.0, axis=(1, 2)).mean() * 100
        sign_name = id_to_class.get(int(y_test[i]), str(y_test[i]))

        if s0_pct > s1_pct + 5:
            dom = "Slot 0"
            slot0_dom += 1
        elif s1_pct > s0_pct + 5:
            dom = "Slot 1 (FLAG)"
            slot1_dom += 1
        else:
            dom = "Both / Tie"
            both_or_tie += 1

        rows.append((sign_name, s0_pct, s1_pct, dom))

    for sign_name, s0_pct, s1_pct, dom in sorted(rows):
        print(f"{sign_name:<20} {s0_pct:>9.1f}% {s1_pct:>9.1f}% {dom:>15}")

    print("-" * 60)
    print(f"Summary -> Slot 0 dominant: {slot0_dom} | Slot 1 dominant: {slot1_dom} | Both/Tie: {both_or_tie}")


def evaluate_counterfactuals(model_name: str, model_path: str, x_path: str, y_path: str, signers: list[str], is_wrist_relative: bool):
    print(f"\n=== 2. ZERO-RETRAINING COUNTERFACTUAL TEST: {model_name} ===")
    if not (os.path.exists(model_path) and os.path.exists(x_path) and os.path.exists(y_path)):
        print(f"Skipping {model_name}: one or more files not found ({model_path}, {x_path}).")
        return

    X_test = np.load(x_path)
    y_test = np.load(y_path)
    model = tf.keras.models.load_model(model_path)

    u14_idx = [i for i, s in enumerate(signers) if s == "User014"]
    X_u14 = X_test[u14_idx]
    y_u14 = y_test[u14_idx]

    conditions = [
        ("Original (Baseline)", False, False),
        ("Swap Slots Only", True, False),
        ("Swap Slots + Mirror X", True, True),
    ]

    for label, swap, mirror in conditions:
        X_mod = transform_sequences(X_u14, swap_slots=swap, mirror_x=mirror, is_wrist_relative=is_wrist_relative)
        probs = model.predict(X_mod, verbose=0)
        preds = np.argmax(probs, axis=1)
        correct = int(np.sum(preds == y_u14))
        acc = correct / len(y_u14) * 100
        print(f"{label:<25}: {correct:2d} / {len(y_u14)}  ({acc:5.2f}%)")


def main():
    df = pd.read_csv(LABELS_CSV)
    signers = extract_signer_ids(df)
    id_to_class = load_id_to_class(CLASS_MAP_PATH)

    X_v3 = np.load(V3_X_TEST)
    y_v3 = np.load(V3_Y_TEST)

    if len(signers) != len(X_v3):
        raise ValueError(
            f"Row count mismatch: labels.csv has {len(signers)} rows, "
            f"but X_test.npy has {len(X_v3)} samples."
        )

    audit_user014_per_sign(X_v3, y_v3, signers, id_to_class)

    evaluate_counterfactuals("V1 (Raw coords)", V1_MODEL, V1_X_TEST, V1_Y_TEST, signers, is_wrist_relative=False)
    evaluate_counterfactuals("V3 (Wrist-relative)", V3_MODEL, V3_X_TEST, V3_Y_TEST, signers, is_wrist_relative=True)


if __name__ == "__main__":
    main()