"""
Final test evaluation and result tables (Jomana).

Run this ONLY AFTER all training and model selection are finished,
because it is the only place where the held-out test set is used.

It compares THREE models, each trained with the same 3 seeds on the same split:
    MLP baseline  vs  original GRU  vs  improved GRU (GRU + Dropout)

For every run it saves: confusion matrix (counts + row-normalized), per-class
precision/recall/F1, accuracy, balanced accuracy, macro/weighted F1, Cohen's kappa, MCC.
Then it builds the comparison tables and plots in results/figures/:
  - main comparison table (paper vs MLP vs original GRU vs improved GRU)
  - confusion matrices of all models side by side
  - most confused activity pairs
  - per-class F1 heatmap, per-seed accuracy, validation curves
  - accuracy per participant

Run from the repository root:
    python src/evaluation.py
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             cohen_kappa_score, confusion_matrix, ConfusionMatrixDisplay,
                             f1_score, matthews_corrcoef)

# ---------------- settings ----------------
DATA_DIR = Path("dataset/processed_gru")
RESULTS_DIR = Path("results")
FIG_DIR = RESULTS_DIR / "figures"
SEEDS = [17, 42, 2026]    # must match SEEDS in src/train.py and src/baseline.py

# name shown in tables -> (results folder name, folder holding seed_X/best_model.keras)
MODELS = {
    "MLP baseline": ("baseline", RESULTS_DIR / "baseline"),
    "Original GRU": ("original_gru", RESULTS_DIR / "original_gru"),
    "Improved GRU": ("improved_gru", RESULTS_DIR / "improved_gru"),
}

ACTIVITY_NAMES = {"dws": "Downstairs", "ups": "Upstairs", "sit": "Sitting",
                  "std": "Standing", "wlk": "Walking", "jog": "Jogging"}

# (key in the metrics dict, column name in the tables)
METRIC_COLUMNS = [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced acc."),
                  ("macro_f1", "Macro F1"), ("weighted_f1", "Weighted F1"),
                  ("kappa", "Cohen kappa"), ("mcc", "MCC")]

# Reported in the paper (WISDM dataset). Only the accuracy is used here.
PAPER_ACCURACY_WISDM = 0.9708


def load_test_data():
    X = np.load(DATA_DIR / "X_test.npy").astype("float32")
    y = np.load(DATA_DIR / "y_test.npy").astype("int64")
    encoder = joblib.load(DATA_DIR / "label_encoder.joblib")
    class_names = encoder.classes_.tolist()   # ['dws','jog','sit','std','ups','wlk']
    meta_path = DATA_DIR / "test_window_metadata.csv"
    meta = pd.read_csv(meta_path) if meta_path.exists() else None
    if meta is not None and len(meta) != len(y):
        meta = None                           # not aligned, do not use it
    return X, y, class_names, meta


def pretty(class_names):
    return [ACTIVITY_NAMES.get(c, c) for c in class_names]


# ---------------- confusion matrix drawing ----------------
def draw_confusion_pair(cm, class_names, title, path):
    """One figure with two panels: counts (left) and row-normalized (right)."""
    names = pretty(class_names)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    ConfusionMatrixDisplay(cm, display_labels=names).plot(
        ax=axes[0], cmap="Blues", colorbar=False, values_format="d", xticks_rotation=45)
    axes[0].set_title("Counts")
    ConfusionMatrixDisplay(cm_norm, display_labels=names).plot(
        ax=axes[1], cmap="Blues", colorbar=False, values_format=".2f", xticks_rotation=45)
    axes[1].set_title("Row-normalized (share of each true class)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_comparison(cms, class_names):
    """Row-normalized confusion matrices of all models side by side."""
    names = pretty(class_names)
    fig, axes = plt.subplots(1, len(cms), figsize=(6.5 * len(cms), 6))
    for ax, (label, cm) in zip(np.atleast_1d(axes), cms.items()):
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ConfusionMatrixDisplay(cm_norm, display_labels=names).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format=".2f", xticks_rotation=45)
        ax.set_title(label)
    fig.suptitle("Test confusion matrices (row-normalized, all seeds combined)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_matrices_comparison.png", dpi=150)
    plt.close(fig)


def make_top_confusions(cms, class_names, top_k=5):
    """The most frequent mistakes of every model (true class -> predicted class)."""
    names = pretty(class_names)
    rows = []
    for label, cm in cms.items():
        errors = []
        for i in range(len(names)):
            for j in range(len(names)):
                if i != j and cm[i, j] > 0:
                    errors.append((cm[i, j], i, j))
        errors.sort(reverse=True)
        for count, i, j in errors[:top_k]:
            rows.append({"model": label, "true_class": names[i], "predicted_as": names[j],
                         "count": int(count),
                         "percent_of_true_class": round(100 * count / cm[i].sum(), 2)})
    table = pd.DataFrame(rows)
    table.to_csv(FIG_DIR / "top_confusions.csv", index=False)
    print("\nMost frequent mistakes:\n", table.to_string(index=False))


# ---------------- evaluating the models ----------------
def evaluate_model(model_path, out_dir, title, X, y, class_names):
    """Predict on the test set and save the confusion matrix and report.
    Returns (overall metrics dict, per-class report dict, confusion matrix, predictions)."""
    import tensorflow as tf    # imported here so the helper functions work without TF

    out_dir.mkdir(parents=True, exist_ok=True)
    model = tf.keras.models.load_model(model_path)
    y_pred = model.predict(X, verbose=0).argmax(axis=1)

    labels = list(range(len(class_names)))
    metrics = {
        "accuracy": accuracy_score(y, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y, y_pred),
        "macro_f1": f1_score(y, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y, y_pred, average="weighted", zero_division=0),
        "kappa": cohen_kappa_score(y, y_pred),
        "mcc": matthews_corrcoef(y, y_pred),
    }

    # per-class precision / recall / F1
    report = classification_report(y, y_pred, labels=labels, target_names=class_names,
                                   output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(out_dir / "classification_report.csv")
    (out_dir / "classification_report.txt").write_text(
        classification_report(y, y_pred, labels=labels, target_names=class_names,
                              zero_division=0))

    # confusion matrix (counts and normalized)
    cm = confusion_matrix(y, y_pred, labels=labels)
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(out_dir / "confusion_matrix.csv")
    draw_confusion_pair(cm, class_names, "Test confusion matrix: " + title,
                        out_dir / "confusion_matrix.png")

    (out_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"{title}: accuracy={metrics['accuracy']:.4f}  macro F1={metrics['macro_f1']:.4f}  "
          f"kappa={metrics['kappa']:.4f}")
    return metrics, report, cm, y_pred


def evaluate_all_seeds(model_label, folder, ckpt_root, X, y, class_names, meta):
    """Evaluate the seeds of one model. Returns a dict with the result tables."""
    seed_rows, class_rows, participant_rows = [], [], []
    cm_sum = np.zeros((len(class_names), len(class_names)), dtype=np.int64)
    for seed in SEEDS:
        ckpt = ckpt_root / f"seed_{seed}" / "best_model.keras"
        if not ckpt.exists():
            print("Missing checkpoint, skipping:", ckpt)
            continue
        out_dir = RESULTS_DIR / folder / f"seed_{seed}"
        metrics, report, cm, y_pred = evaluate_model(
            ckpt, out_dir, f"{model_label} seed {seed}", X, y, class_names)
        seed_rows.append({"model": model_label, "seed": seed, **metrics})
        cm_sum += cm
        for c in class_names:
            class_rows.append({"model": model_label, "seed": seed, "class": c,
                               "precision": report[c]["precision"],
                               "recall": report[c]["recall"],
                               "f1": report[c]["f1-score"]})
        if meta is not None:      # accuracy for every participant
            per_person = (pd.Series(y_pred == y).groupby(meta["participantID"].values).mean())
            for pid, acc in per_person.items():
                participant_rows.append({"model": model_label, "seed": seed,
                                         "participantID": int(pid), "accuracy": acc})

    seed_table = pd.DataFrame(seed_rows)
    if not seed_table.empty:
        seed_table.to_csv(RESULTS_DIR / folder / "three_seed_test_results.csv", index=False)
        # confusion matrix of all seeds combined
        pd.DataFrame(cm_sum, index=class_names, columns=class_names).to_csv(
            RESULTS_DIR / folder / "confusion_matrix_all_seeds.csv")
        draw_confusion_pair(cm_sum, class_names,
                            f"{model_label}: all {len(seed_table)} seeds combined",
                            RESULTS_DIR / folder / "confusion_matrix_all_seeds.png")
    return {"seeds": seed_table, "classes": pd.DataFrame(class_rows),
            "cm": cm_sum, "participants": pd.DataFrame(participant_rows)}


# ---------------- tables ----------------
def mean_std(table, col):
    std = table[col].std(ddof=1) if len(table) > 1 else 0.0
    return table[col].mean(), std


def make_main_table(seed_tables):
    """Main table: paper (WISDM) vs MLP vs original GRU vs improved GRU (MotionSense)."""
    rows = [{"Model": "GRU (paper)", "Dataset": "WISDM", "Runs": "-",
             "Accuracy": PAPER_ACCURACY_WISDM, "Accuracy std": None}]
    for label, table in seed_tables.items():
        if table.empty:
            continue
        acc, acc_std = mean_std(table, "accuracy")
        row = {"Model": label + " (mean of seeds)", "Dataset": "MotionSense",
               "Runs": len(table), "Accuracy": acc, "Accuracy std": acc_std}
        for key, col in METRIC_COLUMNS[1:]:
            row[col] = table[key].mean()
        rows.append(row)
    main = pd.DataFrame(rows)
    main.to_csv(FIG_DIR / "comparison_table.csv", index=False)

    # markdown version for the report / README
    def fmt(v):
        return "not reported" if pd.isna(v) else f"{v:.4f}"
    other = [col for _, col in METRIC_COLUMNS[1:]]
    lines = ["| Model | Dataset | Runs | Accuracy (mean ± std) | " + " | ".join(other) + " |",
             "|---|---|---|---|" + "---|" * len(other)]
    for _, r in main.iterrows():
        acc = fmt(r["Accuracy"]) if pd.isna(r["Accuracy std"]) else f"{r['Accuracy']:.4f} ± {r['Accuracy std']:.4f}"
        cells = [fmt(r.get(c)) for c in other]
        lines.append(f"| {r['Model']} | {r['Dataset']} | {r['Runs']} | {acc} | " + " | ".join(cells) + " |")
    print("\n" + "\n".join(lines))
    return main, lines


def make_difference_table(seed_tables, md_lines):
    """Shows how much better one model is than another (mean over seeds)."""
    pairs = [("Original GRU", "MLP baseline"),
             ("Improved GRU", "MLP baseline"),
             ("Improved GRU", "Original GRU")]
    rows = []
    for a, b in pairs:
        if seed_tables[a].empty or seed_tables[b].empty:
            continue
        rows.append({"comparison": f"{a} - {b}",
                     "accuracy_diff": seed_tables[a]["accuracy"].mean() - seed_tables[b]["accuracy"].mean(),
                     "macro_f1_diff": seed_tables[a]["macro_f1"].mean() - seed_tables[b]["macro_f1"].mean()})
    diff = pd.DataFrame(rows)
    diff.to_csv(FIG_DIR / "differences.csv", index=False)
    md_lines += ["", "Differences (mean over seeds, positive = first model is better):", "",
                 "| Comparison | Accuracy diff | Macro F1 diff |", "|---|---|---|"]
    for _, r in diff.iterrows():
        md_lines.append(f"| {r['comparison']} | {r['accuracy_diff']:+.4f} | {r['macro_f1_diff']:+.4f} |")
    (FIG_DIR / "comparison_table.md").write_text("\n".join(md_lines) + "\n")
    print("\n", diff.round(4).to_string(index=False))


def make_per_class_table(class_tables):
    """Per-class precision / recall / F1, averaged over seeds, for all models."""
    all_classes = pd.concat([t for t in class_tables.values() if not t.empty])
    mean = all_classes.groupby(["class", "model"])[["precision", "recall", "f1"]].mean()
    mean = mean.round(4).reset_index()
    mean.to_csv(FIG_DIR / "per_class_comparison.csv", index=False)
    return mean


def make_participant_table(participant_tables):
    """Test accuracy of every participant (mean over seeds), one column per model."""
    tables = [t for t in participant_tables.values() if not t.empty]
    if not tables:
        return None
    long = pd.concat(tables)
    wide = long.groupby(["participantID", "model"])["accuracy"].mean().unstack("model")
    wide.round(4).to_csv(FIG_DIR / "per_participant_accuracy.csv")
    return wide


# ---------------- plots ----------------
def plot_model_comparison(seed_tables):
    labels = [k for k, t in seed_tables.items() if not t.empty]
    x = np.arange(len(labels))
    acc = [mean_std(seed_tables[k], "accuracy") for k in labels]
    f1 = [mean_std(seed_tables[k], "macro_f1") for k in labels]
    plt.figure(figsize=(7, 4))
    plt.bar(x - 0.2, [a[0] for a in acc], 0.4, yerr=[a[1] for a in acc], capsize=4, label="Accuracy")
    plt.bar(x + 0.2, [f[0] for f in f1], 0.4, yerr=[f[1] for f in f1], capsize=4, label="Macro F1")
    plt.xticks(x, labels)
    plt.ylim(0, 1.0)
    plt.title("MotionSense test results (mean of seeds, bars = std)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "model_comparison.png", dpi=150)
    plt.close()


def plot_per_seed(seed_tables):
    labels = [k for k, t in seed_tables.items() if not t.empty]
    x = np.arange(len(SEEDS))
    width = 0.8 / max(len(labels), 1)
    plt.figure(figsize=(8, 4))
    for i, k in enumerate(labels):
        t = seed_tables[k].set_index("seed").reindex(SEEDS)
        plt.bar(x + i * width, t["accuracy"], width, label=k)
    plt.xticks(x + width * (len(labels) - 1) / 2, [f"seed {s}" for s in SEEDS])
    plt.ylabel("Test accuracy")
    low = min(t["accuracy"].min() for t in seed_tables.values() if not t.empty)
    plt.ylim(max(0, low - 0.05), 1.0)
    plt.title("Test accuracy of every run")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "per_seed_accuracy.png", dpi=150)
    plt.close()


def plot_per_class_f1(per_class, class_names):
    """Heatmap: F1 of every class for every model."""
    pivot = per_class.pivot(index="model", columns="class", values="f1")
    pivot = pivot[[c for c in class_names if c in pivot.columns]]
    fig, ax = plt.subplots(figsize=(9, 1.2 + 0.8 * len(pivot)))
    im = ax.imshow(pivot.values, cmap="YlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(pivot.shape[1]))
    ax.set_xticklabels(pretty(pivot.columns))
    ax.set_yticks(range(pivot.shape[0]))
    ax.set_yticklabels(pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.values[i, j]:.3f}", ha="center", va="center")
    ax.set_title("Per-class F1 on the test set (mean of seeds)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "per_class_f1_heatmap.png", dpi=150)
    plt.close(fig)


def plot_participants(wide):
    """Boxplot: how much the accuracy differs between participants."""
    if wide is None:
        return
    plt.figure(figsize=(7, 4))
    plt.boxplot([wide[c].dropna() for c in wide.columns])
    plt.xticks(range(1, len(wide.columns) + 1), wide.columns)
    plt.ylabel("Accuracy of one participant")
    plt.title("Test accuracy per participant (each box = all participants)")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "per_participant_accuracy.png", dpi=150)
    plt.close()


def plot_validation_curves(seed=42):
    """Validation accuracy and loss of the three models in one figure (one seed)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    drawn = False
    for label, (folder, root) in MODELS.items():
        hist_path = root / f"seed_{seed}" / "history.json"
        if not hist_path.exists():
            continue
        h = json.loads(hist_path.read_text())
        axes[0].plot(h["val_accuracy"], label=label)
        axes[1].plot(h["val_loss"], label=label)
        drawn = True
    if not drawn:
        plt.close(fig)
        return
    axes[0].set_title(f"Validation accuracy (seed {seed})")
    axes[1].set_title(f"Validation loss (seed {seed})")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "validation_curves_comparison.png", dpi=150)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    X, y, class_names, meta = load_test_data()
    print("Test windows:", X.shape, " classes:", class_names)

    # Evaluate MLP, original GRU and improved GRU (3 seeds each).
    results = {}
    for label, (folder, ckpt_root) in MODELS.items():
        results[label] = evaluate_all_seeds(label, folder, ckpt_root, X, y, class_names, meta)

    seed_tables = {k: r["seeds"] for k, r in results.items()}
    if all(t.empty for t in seed_tables.values()):
        print("No checkpoints found. Train the models first.")
        return
    cms = {k: r["cm"] for k, r in results.items() if not r["seeds"].empty}

    # Tables
    _, md_lines = make_main_table(seed_tables)
    make_difference_table(seed_tables, md_lines)
    per_class = make_per_class_table({k: r["classes"] for k, r in results.items()})
    make_top_confusions(cms, class_names)
    participants = make_participant_table({k: r["participants"] for k, r in results.items()})

    # Plots
    plot_confusion_comparison(cms, class_names)
    plot_model_comparison(seed_tables)
    plot_per_seed(seed_tables)
    plot_per_class_f1(per_class, class_names)
    plot_participants(participants)
    plot_validation_curves(seed=42)
    print("\nAll results saved in", RESULTS_DIR)


if __name__ == "__main__":
    main()