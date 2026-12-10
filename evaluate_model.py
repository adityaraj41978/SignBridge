import numpy as np
import tensorflow as tf
import json
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix

DATA = Path("model_data")
MODEL_PATH = Path("trained_model/best_model.keras")

# Load the best checkpoint
model = tf.keras.models.load_model(MODEL_PATH)

# Load untouched test data
X_test = np.load(DATA / "X_test.npy")
y_test = np.load(DATA / "y_test.npy")

# Load class names
with open(DATA / "class_mapping.json") as f:
    class_mapping = json.load(f)

id_to_class = {
    int(value): key for key, value in class_mapping.items()
}

# Predict
predictions = model.predict(X_test, verbose=0)
y_pred = np.argmax(predictions, axis=1)

# Overall accuracy
accuracy = np.mean(y_pred == y_test)

print("\nTEST ACCURACY:", round(accuracy * 100, 2), "%")

# Per-class results
class_names = [
    id_to_class[i] for i in range(len(id_to_class))
]

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(
    y_test,
    y_pred,
    labels=list(range(len(class_names)))
))