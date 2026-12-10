
import numpy as np
import tensorflow as tf
import json
from pathlib import Path
from tensorflow.keras import layers, models, callbacks, regularizers

# -----------------------------
# 1. Reproducibility
# -----------------------------
np.random.seed(42)
tf.random.set_seed(42)

DATA = Path("model_data")
OUTPUT = Path("trained_model_v2")
OUTPUT.mkdir(exist_ok=True)

# -----------------------------
# 2. Load dataset
# -----------------------------
X_train = np.load(DATA / "X_train.npy")
y_train = np.load(DATA / "y_train.npy")

X_val = np.load(DATA / "X_validation.npy")
y_val = np.load(DATA / "y_validation.npy")

with open(DATA / "class_mapping.json") as f:
    class_mapping = json.load(f)

num_classes = len(class_mapping)

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)
print("Number of classes:", num_classes)

# -----------------------------
# 3. Hand-slot augmentation
# -----------------------------
def swap_hand_slots(sequence):
    sequence = sequence.copy()
    sequence[:, [0, 1], :, :] = sequence[:, [1, 0], :, :]
    return sequence

rng = np.random.default_rng(42)

for i in range(len(X_train)):
    if rng.random() < 0.5:
        sequence = X_train[i].reshape(30, 2, 21, 3)
        X_train[i] = swap_hand_slots(sequence).reshape(30, 126)

print("Hand-slot augmentation applied.")

# -----------------------------
# 4. Build frame-validity mask
# -----------------------------
# A frame is valid if at least one hand has landmarks.
train_mask = np.any(X_train.reshape(-1, 30, 2, 21, 3) != 0, axis=(2, 3, 4))
val_mask = np.any(X_val.reshape(-1, 30, 2, 21, 3) != 0, axis=(2, 3, 4))

# -----------------------------
# 5. Build LSTM model
# -----------------------------
inputs = layers.Input(shape=(30, 126), name="landmarks")
mask_input = layers.Input(shape=(30,), dtype=tf.bool, name="frame_mask")

x = layers.LSTM(
    128,
    return_sequences=True,
    dropout=0.25,
    kernel_regularizer=regularizers.l2(0.001)
)(inputs, mask=mask_input)

x = layers.LSTM(
    64,
    dropout=0.25,
    kernel_regularizer=regularizers.l2(0.001)
)(x)

x = layers.Dense(
    64,
    activation="relu",
    kernel_regularizer=regularizers.l2(0.001)
)(x)

x = layers.Dropout(0.4)(x)

outputs = layers.Dense(num_classes, activation="softmax")(x)

model = models.Model(
    inputs=[inputs, mask_input],
    outputs=outputs
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -----------------------------
# 6. Callbacks
# -----------------------------
early_stop = callbacks.EarlyStopping(
    monitor="val_loss",
    patience=15,
    restore_best_weights=True
)

checkpoint = callbacks.ModelCheckpoint(
    OUTPUT / "best_model.keras",
    monitor="val_loss",
    save_best_only=True
)

reduce_lr = callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=5,
    min_lr=0.00001
)

# -----------------------------
# 7. Train
# -----------------------------
history = model.fit(
    [X_train, train_mask],
    y_train,
    validation_data=([X_val, val_mask], y_val),
    epochs=100,
    batch_size=16,
    callbacks=[early_stop, checkpoint, reduce_lr]
)

# -----------------------------
# 8. Save history
# -----------------------------
np.save(
    OUTPUT / "training_history.npy",
    history.history,
    allow_pickle=True
)

print("\nTraining complete.")
print("Best model saved at:", OUTPUT / "best_model.keras")
