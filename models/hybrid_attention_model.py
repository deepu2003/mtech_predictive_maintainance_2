from tensorflow.keras.layers import (
    Input,
    Conv1D,
    MaxPooling1D,
    LSTM,
    GRU,
    Bidirectional,
    Dense,
    Dropout,
    MultiHeadAttention,
    GlobalAveragePooling1D,
    Add,
    LayerNormalization
)
from tensorflow.keras.models import Model

def build_hybrid_attention_model(input_shape=(30, 24)):
    """
    Build an advanced CNN-LSTM-GRU model with Self-Attention.
    Combines Conv1D feature extraction, Bidirectional LSTM, GRU refining,
    and Multi-Head Self-Attention for state-of-the-art RUL prediction.
    """
    inputs = Input(shape=input_shape)
    
    # 1. Convolutional Spatial Feature Extraction
    x = Conv1D(
        filters=32,
        kernel_size=3,
        activation="relu",
        padding="same"
    )(inputs)
    x = MaxPooling1D(pool_size=2)(x) # Temporal dimension downsampled to 15
    
    # 2. Sequential Deep Recurrent Feature Extraction
    # Bidirectional LSTM to capture bidirectional sequence context
    x = Bidirectional(LSTM(48, return_sequences=True))(x)
    
    # GRU to refine predictions and optimize parameters (edge efficiency)
    x = GRU(48, return_sequences=True)(x)
    
    # 3. Multi-Head Self-Attention over sequence steps
    attention = MultiHeadAttention(
        num_heads=2,
        key_dim=16
    )(x, x)
    attention = Dropout(0.2)(attention)
    
    # Residual addition and normalization
    x = Add()([x, attention])
    x = LayerNormalization(epsilon=1e-6)(x)
    
    # 4. Pooling & Dense Output
    x = GlobalAveragePooling1D()(x)
    
    x = Dense(32, activation="relu")(x)
    x = Dropout(0.2)(x)
    
    outputs = Dense(1)(x)
    
    model = Model(inputs, outputs)
    return model

if __name__ == "__main__":
    model = build_hybrid_attention_model()
    model.summary()
