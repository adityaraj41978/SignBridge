import numpy as np
import json
from tensorflow.keras.models import load_model
from sklearn.metrics import accuracy_score, classification_report

# Load test data
X_test = np.load("model_data/X_test.npy")
y_test = np.load("model_data/y_test.npy")

# Build frame masks
X_test_reshaped = X_test.reshape(-1, 30, 2, 21, 3)
test_mask = np.any(X_test_reshaped != 0, axis=(2, 3, 4))

# Load best v2 model
model = load_model("trained_model_v2/best_model.keras")

# Predict
predictions = model.predict([X_test, test_mask])
y_pred = np.argmax(predictions, axis=1)

# Load class names
with open("model_data/class_mapping.json") as f:
    class_mapping = json.load(f)

class_names = [name for name, index in
               sorted(class_mapping.items(), key=lambda item: item[1])]

print("Test accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification report:\n")
print(classification_report(
    y_test,
    y_pred,
    labels=range(len(class_names)),
    target_names=class_names,
    zero_division=0
))