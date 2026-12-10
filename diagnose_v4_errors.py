import json
import re
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import tensorflow as tf

V4_X_TEST = "model_data_v4/X_test.npy"
V4_Y_TEST = "model_data_v4/y_test.npy"
V4_MODEL = "trained_model_v4/best_model.keras"
CLASS_MAP_PATH = "model_data_v3/class_mapping.json"
LABELS_CSV = "processed_data_v2/test/labels.csv"


def load_id_to_class(path: str) -> dict[int, str]:
    with open(path, "r") as f:
        mapping = json.load(f)
    first_val = next(iter(mapping.values()))
    if isinstance(first_val, int):
        return {v: k for k, v in mapping.items()}
    return {int(k): v for k, v in mapping.items()}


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
    X_test = np.load(V4_X_TEST)
    y_test = np.load(V4_Y_TEST)
    id_to_class = load_id_to_class(CLASS_MAP_PATH)
    signers = extract_signer_ids(LABELS_CSV)

    model = tf.keras.models.load_model(V4_MODEL)
    probs = model.predict(X_test, verbose=0)
    preds = np.argmax(probs, axis=1)

    # Hand presence flags in V4: index 66 (Slot 0) and index 133 (Slot 1)
    any_hand = (X_test[:, :, 66] > 0.5) | (X_test[:, :, 133] > 0.5)
    detected_frames = any_hand.sum(axis=1)  # out of 30

    correct_mask = preds == y_test
    print("=== 1. DETECTION QUALITY: CORRECT vs. WRONG ===")
    print(f"Correct ({correct_mask.sum():2d} clips): avg {detected_frames[correct_mask].mean():.1f} / 30 detected frames")
    print(f"Wrong   ({(~correct_mask).sum():2d} clips): avg {detected_frames[~correct_mask].mean():.1f} / 30 detected frames")

    print("\n=== 2. ALL MISCLASSIFIED TEST CLIPS ===")
    print(f"{'Signer':<8} {'True Sign':<14} {'Predicted':<14} {'Conf':>6} {'TrueP':>6} {'DetFr':>7}")
    print("-" * 62)

    class_stats = defaultdict(lambda: [0, 0])  # [correct, total]
    confusions = Counter()

    for i in range(len(y_test)):
        true_name = id_to_class[int(y_test[i])]
        pred_name = id_to_class[int(preds[i])]
        class_stats[true_name][1] += 1
        if preds[i] == y_test[i]:
            class_stats[true_name][0] += 1
        else:
            conf = probs[i, preds[i]] * 100
            true_p = probs[i, y_test[i]] * 100
            confusions[(true_name, pred_name)] += 1
            print(f"{signers[i]:<8} {true_name:<14} {pred_name:<14} {conf:5.1f}% {true_p:5.1f}% {detected_frames[i]:4d}/30")

    print("\n=== 3. SIGNS WITH ERRORS (WORST TO BEST) ===")
    for sign, (c, tot) in sorted(class_stats.items(), key=lambda x: (x[1][0], x[0])):
        if c < tot:
            print(f"  {sign:<14}: {c} / {tot} correct")

    print("\n=== 4. REPEATED CONFUSIONS ===")
    repeated = [(pair, cnt) for pair, cnt in confusions.most_common() if cnt > 1]
    if repeated:
        for (t, p), cnt in repeated:
            print(f"  {t} -> {p} ({cnt}x)")
    else:
        print("  No pair repeated more than once (errors are spread across different pairs).")


if __name__ == "__main__":
    main()