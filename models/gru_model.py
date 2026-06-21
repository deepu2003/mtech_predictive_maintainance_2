from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout
from tensorflow.keras.optimizers import Adam

def build_gru_model(input_shape=(30, 24)):
    """
    Build a standard Gated Recurrent Unit (GRU) model.
    Suited for lightweight and efficient edge inference.
    """
    model = Sequential([
        GRU(
            64,
            input_shape=input_shape
        ),
        Dropout(0.2),
        Dense(1)
    ])
    return model

if __name__ == "__main__":
    model = build_gru_model()
    model.summary()
