import tensorflow as tf
from tensorflow.keras.layers import (
    Input,
    Conv1D,
    MaxPooling1D,
    Dense,
    Dropout,
    LayerNormalization,
    MultiHeadAttention,
    GlobalAveragePooling1D,
    Add
)
from tensorflow.keras.models import Model

class DistillingLayer(tf.keras.layers.Layer):
    """
    Distilling layer downsamples the sequence dimension 
    using 1D convolution and max pooling.
    """
    def __init__(self, filters, **kwargs):
        super(DistillingLayer, self).__init__(**kwargs)
        self.conv = Conv1D(filters=filters, kernel_size=3, padding="same", activation="elu")
        self.pool = MaxPooling1D(pool_size=2)
        self.norm = LayerNormalization()

    def call(self, inputs):
        x = self.conv(inputs)
        x = self.pool(x)
        return self.norm(x)

def build_informer_model(input_shape=(30, 24), num_heads=2, d_model=32, dropout=0.1):
    """
    Build a simplified Informer model.
    Fuses Multi-Head Self-Attention, Distilling Layers (Conv1D + MaxPooling), 
    and Dense outputs.
    """
    inputs = Input(shape=input_shape)
    
    # 1. Input Projection
    x = Dense(d_model)(inputs)
    
    # 2. First Informer Block: Self-Attention
    attn_out_1 = MultiHeadAttention(
        num_heads=num_heads, key_dim=d_model, dropout=dropout
    )(x, x)
    x1 = Add()([x, attn_out_1])
    x1 = LayerNormalization()(x1)
    
    # 3. Distilling block (Downsamples sequence from 30 to 15)
    distilled_1 = DistillingLayer(filters=d_model)(x1)
    
    # 4. Second Informer Block: Self-Attention on distilled sequence
    attn_out_2 = MultiHeadAttention(
        num_heads=num_heads, key_dim=d_model, dropout=dropout
    )(distilled_1, distilled_1)
    x2 = Add()([distilled_1, attn_out_2])
    x2 = LayerNormalization()(x2)
    
    # 5. Output layers
    x_pooled = GlobalAveragePooling1D()(x2)
    x_dense = Dense(16, activation="relu")(x_pooled)
    x_dense = Dropout(dropout)(x_dense)
    
    outputs = Dense(1)(x_dense)
    
    model = Model(inputs, outputs, name="Informer")
    return model

if __name__ == "__main__":
    model = build_informer_model()
    model.summary()
