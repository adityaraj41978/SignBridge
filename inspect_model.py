from tensorflow.keras.models import load_model

model = load_model("trained_model_v2/best_model.keras")

for layer in model.layers:
    print(
        layer.name,
        "|", layer.__class__.__name__,
        "| supports_masking:", layer.supports_masking
    )