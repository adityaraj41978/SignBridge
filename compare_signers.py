import numpy as np
import pandas as pd

X = np.load("model_data_v3/X_train.npy")
train_df = pd.read_csv("processed_data_v2/train/labels.csv")

test_X = np.load("model_data_v3/X_test.npy")
test_df = pd.read_csv("processed_data_v2/test/labels.csv")

def hand_presence(data):
    reshaped = data.reshape(-1, 30, 2, 21, 3)
    # Average presence across all 30 frames
    return np.any(reshaped != 0, axis=(3, 4)).mean(axis=1)

train_presence = hand_presence(X)
test_presence = hand_presence(test_X)

print("TRAINING SIGNERS")
for signer in sorted(train_df["signer"].unique()):
    indices = np.where(train_df["signer"].values == signer)[0]
    print(
        signer,
        "slot 0:", round(train_presence[indices, 0].mean() * 100, 1),
        "% | slot 1:", round(train_presence[indices, 1].mean() * 100, 1), "%"
    )

print("\nTEST SIGNERS")
for signer in sorted(test_df["signer"].unique()):
    indices = np.where(test_df["signer"].values == signer)[0]
    print(
        signer,
        "slot 0:", round(test_presence[indices, 0].mean() * 100, 1),
        "% | slot 1:", round(test_presence[indices, 1].mean() * 100, 1), "%"
    )