import numpy as np
import json
from tensorflow.keras.models import load_model
from sklearn.metrics import accuracy_score, classification_report

X_test = np.load("model_data_v3/X_test.npy")
y_test = np.load("model_data_v3/y_test.npy")

model = load_model("trained_model_v3/best_model.keras")

predictions = model.predict(X_test)
y_pred = np.argmax(predictions, axis=1)

with open("model_data_v3/class_mapping.json") as f:
    class_mapping = json.load(f)

class_names = [
    name for name, index in
    sorted(class_mapping.items(), key=lambda item: item[1])
]

print("V3 Test accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification report:\n")
print(classification_report(
    y_test,
    y_pred,
    labels=range(len(class_names)),
    target_names=class_names,
    zero_division=0
))