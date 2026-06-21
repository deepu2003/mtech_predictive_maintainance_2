from tensorflow.keras.models import load_model

print("Loading model...")

model = load_model("saved_models/lstm_baseline.keras")

print("Model loaded successfully!")

model.summary()