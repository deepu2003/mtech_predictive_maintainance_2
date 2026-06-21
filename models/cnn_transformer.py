import tensorflow as tf

from tensorflow.keras.layers import (
    Input,
    Conv1D,
    MaxPooling1D,
    Dense,
    Dropout,
    LayerNormalization,
    GlobalAveragePooling1D,
    MultiHeadAttention,
    Add
)

from tensorflow.keras.models import Model


# =========================================================
# TRANSFORMER ENCODER BLOCK
# =========================================================

def transformer_encoder(inputs,
                        head_size,
                        num_heads,
                        ff_dim,
                        dropout=0.1):

    # Multi-head attention
    attention = MultiHeadAttention(
        num_heads=num_heads,
        key_dim=head_size
    )(inputs, inputs)

    attention = Dropout(dropout)(
        attention
    )

    x = Add()([inputs, attention])

    x = LayerNormalization(
        epsilon=1e-6
    )(x)

    # Feed-forward network
    ff = Dense(
        ff_dim,
        activation="relu"
    )(x)

    ff = Dense(
        inputs.shape[-1]
    )(ff)

    ff = Dropout(dropout)(
        ff
    )

    x = Add()([x, ff])

    x = LayerNormalization(
        epsilon=1e-6
    )(x)

    return x


# =========================================================
# CNN + TRANSFORMER MODEL
# =========================================================
def build_cnn_transformer():

    inputs = Input(
        shape=(30, 24)
    )

    x = Conv1D(
        filters=32,
        kernel_size=3,
        activation="relu",
        padding="same"
    )(inputs)

    x = MaxPooling1D(
        pool_size=2
    )(x)

    x = transformer_encoder(
        x,
        head_size=16,
        num_heads=2,
        ff_dim=64,
        dropout=0.1
    )

    x = GlobalAveragePooling1D()(x)

    x = Dense(
        32,
        activation="relu"
    )(x)

    x = Dropout(0.2)(x)

    outputs = Dense(1)(x)

    model = Model(
        inputs,
        outputs
    )

    return model


# =========================================================
# MODEL SUMMARY TEST
# =========================================================

if __name__ == "__main__":

    model = build_cnn_transformer()

    model.summary()