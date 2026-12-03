"""Optional final test evaluation. Run only AFTER validation-based model selection is frozen."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("dataset/processed_gru"))
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=Path("results/final_test"))
    p.add_argument("--label-encoder", type=Path, default=Path("dataset/processed_gru/label_encoder.joblib"))
    args = p.parse_args()
    import joblib
    args.output_dir.mkdir(parents=True, exist_ok=True)
    X = np.load(args.data_dir / "X_test.npy").astype("float32")
    y = np.load(args.data_dir / "y_test.npy").astype("int64")
    model = tf.keras.models.load_model(args.checkpoint)
    probs = model.predict(X, verbose=0)
    pred = probs.argmax(axis=1)
    encoder = joblib.load(args.label_encoder)
    names = encoder.classes_.tolist()
    report = classification_report(y, pred, labels=list(range(len(names))),
                                   target_names=names, output_dict=True, zero_division=0)
    metrics = {"accuracy": float(accuracy_score(y, pred)),
               "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
               "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
               "classification_report": report,
               "checkpoint": str(args.checkpoint)}
    (args.output_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    cm = confusion_matrix(y, pred, labels=list(range(len(names))))
    disp = ConfusionMatrixDisplay(cm, display_labels=names)
    fig, ax = plt.subplots(figsize=(8, 7))
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
    ax.set_title("Final Held-out Test Confusion Matrix")
    fig.tight_layout()
    fig.savefig(args.output_dir / "confusion_matrix.png", dpi=180)
    plt.close(fig)
    print(json.dumps({k:v for k,v in metrics.items() if k != "classification_report"}, indent=2))


if __name__ == "__main__":
    main()
