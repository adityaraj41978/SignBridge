import numpy as np

history = np.load(
    "trained_model_v2/training_history.npy",
    allow_pickle=True
).item()

best_epoch = np.argmin(history["val_loss"])

print("Best epoch:", best_epoch + 1)
print("Best training accuracy:", history["accuracy"][best_epoch])
print("Best validation accuracy:", history["val_accuracy"][best_epoch])
print("Best validation loss:", history["val_loss"][best_epoch])