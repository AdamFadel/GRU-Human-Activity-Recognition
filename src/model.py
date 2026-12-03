"""Original paper-inspired two-layer GRU for MotionSense."""
from __future__ import annotations
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_original_gru(input_shape=(225, 3), num_classes=6, learning_rate=0.0025):
    inputs = keras.Input(shape=input_shape, name="sensor_window")
    x = layers.GRU(32, return_sequences=True, name="gru_1")(inputs)
    x = layers.GRU(32, return_sequences=False, name="gru_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="activity_probabilities")(x)
    model = keras.Model(inputs, outputs, name="original_two_layer_gru")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
