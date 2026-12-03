"""Separate bonus candidate: original stacked GRU plus classifier-side Dropout."""
from __future__ import annotations
from tensorflow import keras
from tensorflow.keras import layers


def build_improved_gru(input_shape=(225, 3), num_classes=6,
                       learning_rate=0.0025, dropout_rate=0.20):
    if not 0.0 < dropout_rate < 1.0:
        raise ValueError("dropout_rate must be between 0 and 1")
    inputs = keras.Input(shape=input_shape, name="sensor_window")
    x = layers.GRU(32, return_sequences=True, name="gru_1")(inputs)
    x = layers.GRU(32, return_sequences=False, name="gru_2")(x)
    x = layers.Dropout(dropout_rate, name="classifier_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="activity_probabilities")(x)
    model = keras.Model(inputs, outputs, name="improved_two_layer_gru_dropout")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
