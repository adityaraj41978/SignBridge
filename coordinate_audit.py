import numpy as np

X = np.load("model_data/X_train.npy")
X = X.reshape(-1, 30, 2, 21, 3)

for hand in range(2):
    data = X[:, :, hand, :, :]
    valid = np.any(data != 0, axis=(2, 3))
    points = data[valid]

    print(f"\nHand slot {hand}")
    print("Detected frames:", len(points))

    if len(points):
        print("X range:", points[:, :, 0].min(), points[:, :, 0].max())
        print("Y range:", points[:, :, 1].min(), points[:, :, 1].max())
        print("Z range:", points[:, :, 2].min(), points[:, :, 2].max())