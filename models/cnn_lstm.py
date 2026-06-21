from tensorflow.keras.layers import (
    Input,
    Conv1D,
    MaxPooling1D,
    LSTM,
    Dense,
    Dropout
)
from tensorflow.keras.models import Model

def build_cnn_lstm_model(input_shape=(30, 24)):
    """
    Build a hybrid CNN-LSTM model.
    Fuses spatial sensor-feature extraction (Conv1D) with temporal sequence modeling (LSTM).
    """
    inputs = Input(shape=input_shape)
    
    # Conv1D layer to extract features across sensor readings
    x = Conv1D(
        filters=32,
        kernel_size=3,
        activation="relu",
        padding="same"
    )(inputs)
    
    # MaxPooling to downsample sequence length
    x = MaxPooling1D(pool_size=2)(x)
    
    # LSTM to capture temporal degradation patterns
    x = LSTM(64)(x)
    x = Dropout(0.2)(x)
    
    x = Dense(32, activation="relu")(x)
    x = Dropout(0.2)(x)
    
    outputs = Dense(1)(x)
    
    model = Model(inputs, outputs)
    return model

if __name__ == "__main__":
    model = build_cnn_lstm_model()
    model.summary()
