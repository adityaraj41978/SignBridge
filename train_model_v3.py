import numpy as np
import tensorflow as tf
from pathlib import Path
from tensorflow.keras import layers, models, callbacks

np.random.seed(42)
tf.random.set_seed(42)

DATA = Path("model_data_v3")
OUTPUT = Path("trained_model_v3")
OUTPUT.mkdir(exist_ok=True)

X_train = np.load(DATA / "X_train.npy")
y_train = np.load(DATA / "y_train.npy")

X_val = np.load(DATA / "X_validation.npy")
y_val = np.load(DATA / "y_validation.npy")

num_classes = len(np.load(DATA / "y_train.npy"))
num_classes = 27

print("Training:", X_train.shape)
print("Validation:", X_val.shape)

model = models.Sequential([
    layers.Input(shape=(30, 126)),
    layers.LSTM(128, return_sequences=True),
    layers.Dropout(0.2),
    layers.LSTM(64),
    layers.Dropout(0.2),
    layers.Dense(64, activation="relu"),
    layers.Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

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

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=16,
    callbacks=[early_stop, checkpoint, reduce_lr]
)

np.save(OUTPUT / "training_history.npy", history.history, allow_pickle=True)

print("\nV3 training complete.")