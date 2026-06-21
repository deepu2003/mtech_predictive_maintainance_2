from tensorflow.keras.layers import (
    Input,
    LSTM,
    Bidirectional,
    Dense,
    Dropout,
    MultiHeadAttention,
    GlobalAveragePooling1D
)
from tensorflow.keras.models import Model

def build_bilstm_attention_model(input_shape=(30, 24)):
    """
    Build a Bidirectional LSTM model with Self-Attention.
    Processes sequences in both temporal directions and dynamically weights cycles.
    """
    inputs = Input(shape=input_shape)
    
    # Bidirectional LSTM layer (returns sequences for attention weighting)
    x = Bidirectional(LSTM(64, return_sequences=True))(inputs)
    
    # Self-Attention layer
    attention = MultiHeadAttention(
        num_heads=2,
        key_dim=16
    )(x, x)
    
    attention = Dropout(0.2)(attention)
    
    # Global average pooling over the temporal steps
    x = GlobalAveragePooling1D()(attention)
    
    x = Dense(32, activation="relu")(x)
    x = Dropout(0.2)(x)
    
    outputs = Dense(1)(x)
    
    model = Model(inputs, outputs)
    return model

if __name__ == "__main__":
    model = build_bilstm_attention_model()
    model.summary()
