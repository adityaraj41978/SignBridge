import numpy as np

X = np.load("model_data/X_train.npy")

print("Shape:", X.shape)
print("Data type:", X.dtype)
print("Minimum:", X.min())
print("Maximum:", X.max())
print("Mean:", X.mean())
print("Standard deviation:", X.std())

sample = X[0].reshape(30, 2, 21, 3)

print("\nFirst sample, first frame:")
print(sample[0])

print("\nNon-empty frames:", np.sum(np.any(sample != 0, axis=(1, 2, 3))))