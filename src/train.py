"""
Run exactly three original-GRU and three improved-GRU experiments.
Selection is based on validation only. The test set is deliberately not loaded here.
"""
from __future__ import annotations
import argparse, csv, json, os, random, platform, time
from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, precision_recall_fscore_support

from model import build_original_gru
from improved_model import build_improved_gru

SEEDS = [17, 42, 2026]
BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 0.0025
DROPOUT_RATE = 0.20
TYPICAL_EPOCHS = 30     # only used for the time estimate (early stopping usually ends before 50)

EPOCH_TIMES = []        # seconds of every finished epoch, over all runs
START_TIME = time.time()


def format_time(seconds):
    seconds = int(seconds)
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f"{h}h {m:02d}m" if h else f"{m}m {s:02d}s"


class ProgressTimer(tf.keras.callbacks.Callback):
    """Prints one line per epoch with the time estimate for ALL runs."""

    def __init__(self, run_number, total_runs, name):
        super().__init__()
        self.run_number, self.total_runs, self.name = run_number, total_runs, name

    def on_epoch_begin(self, epoch, logs=None):
        self.t = time.time()

    def on_epoch_end(self, epoch, logs=None):
        EPOCH_TIMES.append(time.time() - self.t)
        avg = sum(EPOCH_TIMES) / len(EPOCH_TIMES)
        done = epoch + 1
        runs_left = self.total_runs - self.run_number
        worst = ((EPOCHS - done) + runs_left * EPOCHS) * avg
        typical = (max(0, TYPICAL_EPOCHS - done) + runs_left * TYPICAL_EPOCHS) * avg
        print(f"[run {self.run_number}/{self.total_runs} {self.name}] epoch {done}/{EPOCHS} | "
              f"{EPOCH_TIMES[-1]:.0f}s/epoch | loss {logs['loss']:.4f} acc {logs['accuracy']:.4f} | "
              f"val_loss {logs['val_loss']:.4f} val_acc {logs['val_accuracy']:.4f} | "
              f"elapsed {format_time(time.time() - START_TIME)} | "
              f"remaining ~{format_time(typical)} (worst case {format_time(worst)})",
              flush=True)


def set_seed(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def load_split(data_dir: Path):
    X_train = np.load(data_dir / "X_train.npy")
    y_train = np.load(data_dir / "y_train.npy")
    X_val = np.load(data_dir / "X_val.npy")
    y_val = np.load(data_dir / "y_val.npy")
    for name, X, y in [("train", X_train, y_train), ("val", X_val, y_val)]:
        if X.ndim != 3 or X.shape[1:] != (225, 3):
            raise ValueError(f"{name} X must have shape (N,225,3), got {X.shape}")
        if y.ndim != 1 or len(X) != len(y):
            raise ValueError(f"{name} labels must be 1-D and match X; got {y.shape}")
        if not np.isfinite(X).all():
            raise ValueError(f"{name} contains NaN or infinite values")
        if set(np.unique(y)) - set(range(6)):
            raise ValueError(f"{name} labels must be integer encoded 0..5")
    return X_train.astype("float32"), y_train.astype("int64"), X_val.astype("float32"), y_val.astype("int64")


def plot_history(history: dict, out_dir: Path, tag: str):
    epochs = range(1, len(history["loss"]) + 1)
    for metric, title in [("accuracy", "Accuracy"), ("loss", "Loss")]:
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, history[metric], label=f"Training {metric}")
        plt.plot(epochs, history[f"val_{metric}"], label=f"Validation {metric}")
        plt.xlabel("Epoch")
        plt.ylabel(title)
        plt.title(f"{tag}: Training and Validation {title}")
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / f"{tag}_{metric}.png", dpi=180)
        plt.close()


def run_one(model_name, seed, X_train, y_train, X_val, y_val, root: Path,
            run_number=1, total_runs=6):
    set_seed(seed)
    tag = f"{model_name}_seed_{seed}"
    run_dir = root / model_name / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    if model_name == "original_gru":
        model = build_original_gru(learning_rate=LEARNING_RATE)
    else:
        model = build_improved_gru(learning_rate=LEARNING_RATE, dropout_rate=DROPOUT_RATE)

    best_path = run_dir / "best_model.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_path), monitor="val_loss", mode="min",
            save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", mode="min", patience=10,
            restore_best_weights=True, verbose=1),
        tf.keras.callbacks.CSVLogger(str(run_dir / "epoch_history.csv")),
        tf.keras.callbacks.TerminateOnNaN(),
        ProgressTimer(run_number, total_runs, f"{model_name} seed {seed}"),
    ]
    hist = model.fit(
        X_train, y_train, validation_data=(X_val, y_val),
        epochs=EPOCHS, batch_size=BATCH_SIZE, shuffle=True,
        callbacks=callbacks, verbose=0,
    )
    # Evaluate the restored best-validation checkpoint on validation only.
    best_model = tf.keras.models.load_model(best_path)
    val_loss, val_accuracy = best_model.evaluate(X_val, y_val, verbose=0)
    probabilities = best_model.predict(X_val, batch_size=BATCH_SIZE, verbose=0)
    predictions = probabilities.argmax(axis=1)
    val_macro_f1 = f1_score(y_val, predictions, average="macro", zero_division=0)
    val_weighted_f1 = f1_score(y_val, predictions, average="weighted", zero_division=0)
    best_epoch = int(np.argmin(hist.history["val_loss"]) + 1)
    plot_history(hist.history, run_dir, tag)
    with (run_dir / "history.json").open("w", encoding="utf-8") as f:
        json.dump({k: [float(v) for v in values] for k, values in hist.history.items()}, f, indent=2)
    metrics = {
        "model": model_name, "seed": seed, "best_epoch": best_epoch,
        "best_val_loss": float(val_loss), "best_val_accuracy": float(val_accuracy),
        "best_val_macro_f1": float(val_macro_f1), "best_val_weighted_f1": float(val_weighted_f1),
        "checkpoint": str(best_path), "history": str(run_dir / "history.json"),
        "framework": f"TensorFlow {tf.__version__}", "python": platform.python_version(),
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, path: Path):
    metrics = ["best_val_loss", "best_val_accuracy", "best_val_macro_f1", "best_val_weighted_f1"]
    summary = []
    for model_name in sorted({r["model"] for r in rows}):
        subset = [r for r in rows if r["model"] == model_name]
        for metric in metrics:
            values = np.asarray([r[metric] for r in subset], dtype=float)
            summary.append({
                "model": model_name, "metric": metric, "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0, "n_runs": len(values)
            })
    write_csv(summary, path)


def main():
    parser = argparse.ArgumentParser()
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "dataset" / "processed")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--models", nargs="+", default=["original_gru"],
                        choices=["original_gru", "improved_gru"],
                        help="which GRU models to train (default: only the original GRU)")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS,
                        help="random seeds to run (default: 17 42 2026)")
    args = parser.parse_args()
    X_train, y_train, X_val, y_val = load_split(args.data_dir)
    rows = []
    # Controlled runs: chosen models x chosen seeds (default: original GRU, 3 seeds).
    run_number = 0
    total_runs = len(args.models) * len(args.seeds)
    for model_name in args.models:
        for seed in args.seeds:
            run_number += 1
            metrics_file = args.output_dir / model_name / f"seed_{seed}" / "metrics.json"
            if metrics_file.exists():      # finished in an earlier session
                print(f"\n=== run {run_number}/{total_runs}: {model_name}, seed={seed} "
                      f"already finished, skipping ===", flush=True)
                rows.append(json.loads(metrics_file.read_text(encoding="utf-8")))
                continue
            print(f"\n=== run {run_number}/{total_runs}: {model_name}, seed={seed} ===", flush=True)
            rows.append(run_one(model_name, seed, X_train, y_train, X_val, y_val,
                                args.output_dir, run_number, total_runs))
    # Summary files cover EVERY finished run (original and improved GRU), not only this command.
    all_rows = []
    for name in ("original_gru", "improved_gru"):
        for seed in SEEDS:
            f = args.output_dir / name / f"seed_{seed}" / "metrics.json"
            if f.exists():
                all_rows.append(json.loads(f.read_text(encoding="utf-8")))
    write_csv(all_rows, args.output_dir / "three_seed_results.csv")
    summarize(all_rows, args.output_dir / "summary.csv")
    metadata = {
        "seeds": args.seeds, "models": args.models, "batch_size": BATCH_SIZE, "max_epochs": EPOCHS,
        "learning_rate": LEARNING_RATE, "dropout_rate": DROPOUT_RATE,
        "selection_data": "validation only", "test_data_loaded": False,
        "train_shape": list(X_train.shape), "validation_shape": list(X_val.shape),
        "class_ids": list(range(6)), "tensorflow": tf.__version__,
    }
    (args.output_dir / "experiment_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Completed {total_runs} training run(s). Test set was not loaded or used.")
    print(f"Results: {args.output_dir}")


if __name__ == "__main__":
    main()