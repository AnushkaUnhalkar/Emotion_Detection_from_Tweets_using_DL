from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Embedding, LSTM, Dense, Dropout,
    Attention, GlobalAveragePooling1D
)

def build_multilabel_model(vocab_size, max_len, num_labels):
    inputs = Input(shape=(max_len,), name="input_layer")

    x = Embedding(
        input_dim=vocab_size,
        output_dim=100,
        input_length=max_len,
        name="embedding_layer"
    )(inputs)

    x = LSTM(
        128,
        return_sequences=True,
        name="lstm_layer"
    )(x)

    attention_out = Attention(name="attention_layer")([x, x])

    x = GlobalAveragePooling1D(name="gap_layer")(attention_out)
    x = Dropout(0.5, name="dropout_layer")(x)

    outputs = Dense(
        num_labels,
        activation="sigmoid",
        name="output_layer"
    )(x)

    model = Model(inputs, outputs)
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model
