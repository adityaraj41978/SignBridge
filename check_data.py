
import numpy as np
import os

folder = "dataset/sign_1"

for file in sorted(os.listdir(folder)):
    if file.endswith(".npy"):
        data = np.load(os.path.join(folder, file))

        print("\nFile:", file)
        print("Shape:", data.shape)
        print("Data type:", data.dtype)
        print("Non-zero values:", np.count_nonzero(data))
