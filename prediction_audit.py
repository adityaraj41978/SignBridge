import numpy as np
import tensorflow as tf
import json
from pathlib import Path
from collections import Counter

model = tf.keras.models.load_model(
    "trained_model/best_model.keras"
)

X = np.load("model_data/X_test.npy")
y = np.load("model_data/y_test.npy")

with open("model_data/class_mapping.json") as f:
    mapping = json.load(f)

id_to_class = {int(v): k for k, v in mapping.items()}

predictions = model.predict(X, verbose=0)
predicted_ids = np.argmax(predictions, axis=1)

counts = Counter(predicted_ids)

print("\nPREDICTION FREQUENCY:")

for class_id in sorted(id_to_class):
    name = id_to_class[class_id]
    print(f"{name:12s}: {counts.get(class_id, 0)}")

print("\nCORRECT / INCORRECT:")
print("Correct:", np.sum(predicted_ids == y))
print("Incorrect:", np.sum(predicted_ids != y))