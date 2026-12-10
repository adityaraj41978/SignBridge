import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.metrics import accuracy_score

X_test = np.load("model_data_v3/X_test.npy")
y_test = np.load("model_data_v3/y_test.npy")

df = pd.read_csv("processed_data_v2/test/labels.csv")

model = load_model("trained_model_v3/best_model.keras")

predictions = model.predict(X_test, verbose=0)
y_pred = np.argmax(predictions, axis=1)

df["actual"] = y_test
df["predicted"] = y_pred
df["correct"] = df["actual"] == df["predicted"]

print("\nAccuracy by signer:\n")

for signer, group in df.groupby("signer"):
    print(
        signer,
        "| Videos:", len(group),
        "| Correct:", group["correct"].sum(),
        "| Accuracy:", round(group["correct"].mean() * 100, 2), "%"
    )