"""
Simple MLP baseline (Jomana).

Trains a small fully-connected network on the SAME windows as the GRU
(dataset/processed_gru/). Each (225, 3) window is flattened to 675 numbers.
It is trained with the same 3 seeds as the GRU models so that the
MLP / original GRU / improved GRU comparison is fair.

Only the training and validation sets are loaded here.
The test set is NOT touched (it is used later by src/evaluation.py).

Run from the repository root:
    python src/baseline.py
"""
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ---------------- settings ----------------
DATA_DIR = Path("dataset/processed_gru")
OUTPUT_DIR = Path("results/baseline")
SEEDS = [17, 42, 2026]   # same seeds as src/train.py
BATCH_SIZE = 64          # same as the GRU
EPOCHS = 50              # same as the GRU
LEARNING_RATE = 0.001


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def build_mlp(input_shape=(225, 3), num_classes=6):
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.Flatten(),                       # (225, 3) -> 675
        layers.Dense(128, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ], name="mlp_baseline")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_curve(history, metric, out_path, seed):
    plt.figure(figsize=(7, 4))
    plt.plot(history[metric], label="Training " + metric)
    plt.plot(history["val_" + metric], label="Validation " + metric)
    plt.xlabel("Epoch")
    plt.ylabel(metric.capitalize())
    plt.title(f"MLP baseline (seed {seed}): {metric}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def run_one(seed, X_train, y_train, X_val, y_val):
    set_seed(seed)
    run_dir = OUTPUT_DIR / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    model = build_mlp()
    if seed == SEEDS[0]:
        model.summary()

    best_path = run_dir / "best_model.keras"
    callbacks = [
        # keep the epoch with the lowest validation loss
        keras.callbacks.ModelCheckpoint(str(best_path), monitor="val_loss",
                                        save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                      restore_best_weights=True),
    ]
    hist = model.fit(X_train, y_train,
                     validation_data=(X_val, y_val),
                     epochs=EPOCHS, batch_size=BATCH_SIZE,
                     callbacks=callbacks, verbose=2)

    # Save history and curves.
    history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    (run_dir / "history.json").write_text(json.dumps(history, indent=2))
    save_curve(history, "accuracy", run_dir / "mlp_accuracy.png", seed)
    save_curve(history, "loss", run_dir / "mlp_loss.png", seed)

    # Validation score of the best model (no test data here).
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"Seed {seed}: best validation accuracy = {val_acc:.4f}")
    info = {"seed": seed, "batch_size": BATCH_SIZE, "epochs_max": EPOCHS,
            "learning_rate": LEARNING_RATE, "val_loss": float(val_loss),
            "val_accuracy": float(val_acc), "tensorflow": tf.__version__}
    (run_dir / "metrics.json").write_text(json.dumps(info, indent=2))


def main():
    # Load train and validation only.
    X_train = np.load(DATA_DIR / "X_train.npy").astype("float32")
    y_train = np.load(DATA_DIR / "y_train.npy").astype("int64")
    X_val = np.load(DATA_DIR / "X_val.npy").astype("float32")
    y_val = np.load(DATA_DIR / "y_val.npy").astype("int64")
    print("Train:", X_train.shape, " Validation:", X_val.shape)

    for seed in SEEDS:
        print(f"\n=== MLP baseline, seed={seed} ===")
        run_one(seed, X_train, y_train, X_val, y_val)
    print("Saved to", OUTPUT_DIR)


if __name__ == "__main__":
    main()