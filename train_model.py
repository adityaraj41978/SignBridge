import numpy as np
import tensorflow as tf
import json
from pathlib import Path
from tensorflow.keras import layers, models, callbacks

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

DATA = Path("model_data")
OUTPUT = Path("trained_model")
OUTPUT.mkdir(exist_ok=True)

# Load prepared data
X_train = np.load(DATA / "X_train.npy")
y_train = np.load(DATA / "y_train.npy")

X_val = np.load(DATA / "X_validation.npy")
y_val = np.load(DATA / "y_validation.npy")

# Load class mapping
with open(DATA / "class_mapping.json") as f:
    class_mapping = json.load(f)

num_classes = len(class_mapping)

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)
print("Number of classes:", num_classes)

# LSTM model
model = models.Sequential([
    layers.Input(shape=(30, 126)),

    layers.Masking(mask_value=0.0),

    layers.LSTM(128, return_sequences=True),
    layers.Dropout(0.3),

    layers.LSTM(64),
    layers.Dropout(0.3),

    layers.Dense(64, activation="relu"),
    layers.Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Save the best model based on validation loss
early_stop = callbacks.EarlyStopping(
    monitor="val_loss",
    patience=12,
    restore_best_weights=True
)

checkpoint = callbacks.ModelCheckpoint(
    OUTPUT / "best_model.keras",
    monitor="val_loss",
    save_best_only=True
)

# Train
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=16,
    callbacks=[early_stop, checkpoint]
)

# Save final training history
np.save(
    OUTPUT / "training_history.npy",
    history.history,
    allow_pickle=True
)

print("\nTraining complete.")
print("Best model saved in:", OUTPUT / "best_model.keras")