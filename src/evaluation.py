
"""
Final test evaluation and result tables (Jomana).

Run ONLY AFTER all training and model selection are finished.

Models:
    1. MLP baseline
    2. Original GRU
    3. Improved GRU (GRU + Dropout)

Each model is evaluated using three seeds:
    17, 42, 2026

Dataset:
    MotionSense

Evaluation includes:
    - Test loss
    - Accuracy and balanced accuracy
    - Macro and weighted precision, recall, F1
    - Per-class sensitivity and specificity
    - Cohen's Kappa and MCC
    - ROC-AUC (macro, micro, weighted)
    - Average Precision (macro, micro, weighted)
    - Per-class ROC-AUC and AP
    - Confusion matrices (counts and normalized)
    - ROC curves
    - Precision-Recall curves
    - Training and validation curves
    - Per-class F1 heatmap
    - Per-seed accuracy
    - Participant-level accuracy
    - Most frequent classification errors
    - Mean +/- standard deviation across seeds

Run from repository root:
    python src/evaluation.py

IMPORTANT:
    The held-out test set is used ONLY in this script.
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    auc,
)

from sklearn.preprocessing import label_binarize


# ============================================================
# 1. SETTINGS
# ============================================================

DATA_DIR = Path("dataset/processed_gru")

RESULTS_DIR = Path("results")
FIG_DIR = RESULTS_DIR / "figures"

SEEDS = [17, 42, 2026]

# Name shown in tables:
# (results folder name, checkpoint root)

MODELS = {
    "MLP baseline": (
        "baseline",
        RESULTS_DIR / "baseline"
    ),

    "Original GRU": (
        "original_gru",
        RESULTS_DIR / "original_gru"
    ),

    "Improved GRU": (
        "improved_gru",
        RESULTS_DIR / "improved_gru"
    ),
}

ACTIVITY_NAMES = {
    "dws": "Downstairs",
    "ups": "Upstairs",
    "sit": "Sitting",
    "std": "Standing",
    "wlk": "Walking",
    "jog": "Jogging",
}

# Published reference result.
# Different dataset: WISDM, not MotionSense.

PAPER_ACCURACY_WISDM = 0.9708


# Metrics included in the final comparison.

METRIC_COLUMNS = [
    ("test_loss", "Test loss"),
    ("accuracy", "Accuracy"),
    ("balanced_accuracy", "Balanced accuracy"),

    ("macro_precision", "Macro precision"),
    ("macro_recall", "Macro sensitivity"),
    ("macro_f1", "Macro F1"),

    ("weighted_precision", "Weighted precision"),
    ("weighted_recall", "Weighted sensitivity"),
    ("weighted_f1", "Weighted F1"),

    ("macro_specificity", "Macro specificity"),

    ("macro_roc_auc", "Macro ROC-AUC"),
    ("micro_roc_auc", "Micro ROC-AUC"),
    ("weighted_roc_auc", "Weighted ROC-AUC"),

    ("macro_average_precision", "Macro AP"),
    ("micro_average_precision", "Micro AP"),
    ("weighted_average_precision", "Weighted AP"),

    ("kappa", "Cohen kappa"),
    ("mcc", "MCC"),
]


PER_CLASS_METRICS = [
    "precision",
    "recall",
    "f1",
    "specificity",
    "roc_auc",
    "average_precision",
]


# ============================================================
# 2. LOAD TEST DATA
# ============================================================

def load_test_data():

    X = np.load(DATA_DIR / "X_test.npy").astype("float32")

    y = np.load(DATA_DIR / "y_test.npy").astype("int64")

    encoder = joblib.load(
        DATA_DIR / "label_encoder.joblib"
    )

    class_names = encoder.classes_.tolist()

    meta_path = DATA_DIR / "test_window_metadata.csv"

    meta = (
        pd.read_csv(meta_path)
        if meta_path.exists()
        else None
    )

    if meta is not None and len(meta) != len(y):

        print(
            "WARNING: Test metadata is not aligned "
            "with X_test. Participant analysis disabled."
        )

        meta = None

    if X.shape[0] != len(y):

        raise ValueError(
            "X_test and y_test have different numbers of samples."
        )

    if len(np.unique(y)) != len(class_names):

        print(
            "WARNING: Not all encoded classes appear in "
            "the test labels. Some ROC-AUC metrics may be undefined."
        )

    return X, y, class_names, meta


def pretty(class_names):

    return [
        ACTIVITY_NAMES.get(c, c)
        for c in class_names
    ]


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def safe_roc_auc(y_true, y_prob, average="macro"):

    try:

        return float(
            roc_auc_score(
                y_true,
                y_prob,
                average=average
            )
        )

    except ValueError:

        return float("nan")


def safe_average_precision(
    y_true,
    y_prob,
    average="macro"
):

    try:

        return float(
            average_precision_score(
                y_true,
                y_prob,
                average=average
            )
        )

    except ValueError:

        return float("nan")


def mean_std(table, col):

    if table.empty or col not in table.columns:

        return np.nan, np.nan

    mean = table[col].mean()

    std = (
        table[col].std(ddof=1)
        if len(table) > 1
        else 0.0
    )

    return mean, std


# ============================================================
# 4. CONFUSION MATRICES
# ============================================================

def draw_confusion_pair(
    cm,
    class_names,
    title,
    path
):

    """Counts and row-normalized confusion matrices."""

    names = pretty(class_names)

    cm_norm = (
        cm /
        np.maximum(
            cm.sum(axis=1, keepdims=True),
            1
        )
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 6)
    )

    ConfusionMatrixDisplay(
        cm,
        display_labels=names
    ).plot(
        ax=axes[0],
        cmap="Blues",
        colorbar=False,
        values_format="d",
        xticks_rotation=45
    )

    axes[0].set_title("Confusion Matrix (Counts)")

    ConfusionMatrixDisplay(
        cm_norm,
        display_labels=names
    ).plot(
        ax=axes[1],
        cmap="Blues",
        colorbar=False,
        values_format=".2f",
        xticks_rotation=45
    )

    axes[1].set_title(
        "Row-Normalized Confusion Matrix"
    )

    fig.suptitle(title)

    fig.tight_layout()

    fig.savefig(path, dpi=150)

    plt.close(fig)


def plot_confusion_comparison(
    cms,
    class_names
):

    """Combined-seed normalized matrices of all models."""

    if not cms:
        return

    names = pretty(class_names)

    fig, axes = plt.subplots(
        1,
        len(cms),
        figsize=(6.5 * len(cms), 6)
    )

    axes = np.atleast_1d(axes)

    for ax, (label, cm) in zip(axes, cms.items()):

        cm_norm = (
            cm /
            np.maximum(
                cm.sum(axis=1, keepdims=True),
                1
            )
        )

        ConfusionMatrixDisplay(
            cm_norm,
            display_labels=names
        ).plot(
            ax=ax,
            cmap="Blues",
            colorbar=False,
            values_format=".2f",
            xticks_rotation=45
        )

        ax.set_title(label)

    fig.suptitle(
        "Test Confusion Matrices - All Seeds Combined"
    )

    fig.tight_layout()

    fig.savefig(
        FIG_DIR / "confusion_matrices_comparison.png",
        dpi=150
    )

    plt.close(fig)


# ============================================================
# 5. ROC AND PRECISION-RECALL CURVES
# ============================================================

def plot_roc_pr_curves(
    y,
    y_prob,
    class_names,
    out_dir,
    title
):

    """
    Multiclass One-vs-Rest ROC and PR curves.

    Saves:
        roc_curves.png
        precision_recall_curves.png
        roc_auc_per_class.csv
        average_precision_per_class.csv
    """

    labels = np.arange(len(class_names))

    y_bin = label_binarize(
        y,
        classes=labels
    )

    names = pretty(class_names)

    roc_rows = []
    pr_rows = []

    # --------------------------------------------------------
    # ROC CURVES
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 7))

    for i, name in enumerate(names):

        # ROC requires both positive and negative samples.

        if len(np.unique(y_bin[:, i])) < 2:
            continue

        fpr, tpr, _ = roc_curve(
            y_bin[:, i],
            y_prob[:, i]
        )

        class_auc = auc(fpr, tpr)

        ax.plot(
            fpr,
            tpr,
            label=f"{name} (AUC={class_auc:.4f})"
        )

        roc_rows.append({
            "class": name,
            "roc_auc": class_auc
        })

    # Micro-average ROC

    if len(np.unique(y_bin.ravel())) == 2:

        fpr_micro, tpr_micro, _ = roc_curve(
            y_bin.ravel(),
            y_prob.ravel()
        )

        micro_auc = auc(
            fpr_micro,
            tpr_micro
        )

        ax.plot(
            fpr_micro,
            tpr_micro,
            linestyle="--",
            linewidth=2,
            label=f"Micro-average (AUC={micro_auc:.4f})"
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle=":",
        label="Random classifier"
    )

    ax.set_xlabel("False Positive Rate")

    ax.set_ylabel("True Positive Rate (Sensitivity)")

    ax.set_title(
        f"{title}: ROC Curves"
    )

    ax.legend(loc="lower right")

    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        out_dir / "roc_curves.png",
        dpi=150
    )

    plt.close(fig)

    pd.DataFrame(roc_rows).to_csv(
        out_dir / "roc_auc_per_class.csv",
        index=False
    )

    # --------------------------------------------------------
    # PRECISION-RECALL CURVES
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 7))

    for i, name in enumerate(names):

        if y_bin[:, i].sum() == 0:
            continue

        precision, recall, _ = precision_recall_curve(
            y_bin[:, i],
            y_prob[:, i]
        )

        ap = average_precision_score(
            y_bin[:, i],
            y_prob[:, i]
        )

        ax.plot(
            recall,
            precision,
            label=f"{name} (AP={ap:.4f})"
        )

        pr_rows.append({
            "class": name,
            "average_precision": ap
        })

    # Micro-average PR

    micro_ap = average_precision_score(
        y_bin.ravel(),
        y_prob.ravel()
    )

    precision_micro, recall_micro, _ = (
        precision_recall_curve(
            y_bin.ravel(),
            y_prob.ravel()
        )
    )

    ax.plot(
        recall_micro,
        precision_micro,
        linestyle="--",
        linewidth=2,
        label=f"Micro-average (AP={micro_ap:.4f})"
    )

    ax.set_xlabel("Recall (Sensitivity)")

    ax.set_ylabel("Precision")

    ax.set_title(
        f"{title}: Precision-Recall Curves"
    )

    ax.legend(loc="best")

    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        out_dir / "precision_recall_curves.png",
        dpi=150
    )

    plt.close(fig)

    pd.DataFrame(pr_rows).to_csv(
        out_dir / "average_precision_per_class.csv",
        index=False
    )

    return roc_rows, pr_rows


# ============================================================
# 6. EVALUATE ONE MODEL
# ============================================================

def evaluate_model(
    model_path,
    out_dir,
    title,
    X,
    y,
    class_names
):

    """
    Evaluate one trained model on the held-out test set.

    Returns:
        metrics
        classification report
        confusion matrix
        predictions
    """

    import tensorflow as tf

    out_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    model = tf.keras.models.load_model(
        model_path
    )

    # --------------------------------------------------------
    # PREDICTIONS
    # --------------------------------------------------------

    y_prob = model.predict(
        X,
        verbose=0
    )

    y_prob = np.asarray(y_prob)

    if y_prob.shape != (len(y), len(class_names)):

        raise ValueError(
            f"Unexpected prediction shape: {y_prob.shape}"
        )

    if not np.isfinite(y_prob).all():

        raise ValueError(
            f"Non-finite predictions found for {title}"
        )

    y_pred = y_prob.argmax(axis=1)

    labels = list(range(len(class_names)))

    y_bin = label_binarize(
        y,
        classes=labels
    )

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    cm = confusion_matrix(
        y,
        y_pred,
        labels=labels
    )

    # --------------------------------------------------------
    # SPECIFICITY
    # --------------------------------------------------------

    total = cm.sum()

    specificity = []

    for i in labels:

        tp = cm[i, i]

        fn = cm[i, :].sum() - tp

        fp = cm[:, i].sum() - tp

        tn = total - tp - fn - fp

        spec = (
            tn / (tn + fp)
            if (tn + fp) > 0
            else 0.0
        )

        specificity.append(spec)

    # --------------------------------------------------------
    # PER-CLASS ROC-AUC AND AP
    # --------------------------------------------------------

    per_class_auc = []
    per_class_ap = []

    for i in labels:

        if len(np.unique(y_bin[:, i])) < 2:

            per_class_auc.append(np.nan)

        else:

            per_class_auc.append(
                roc_auc_score(
                    y_bin[:, i],
                    y_prob[:, i]
                )
            )

        if y_bin[:, i].sum() == 0:

            per_class_ap.append(np.nan)

        else:

            per_class_ap.append(
                average_precision_score(
                    y_bin[:, i],
                    y_prob[:, i]
                )
            )

    # --------------------------------------------------------
    # TEST LOSS
    # --------------------------------------------------------

    test_loss = float(
        np.mean(
            tf.keras.losses.sparse_categorical_crossentropy(
                y,
                y_prob
            ).numpy()
        )
    )

    # --------------------------------------------------------
    # OVERALL METRICS
    # --------------------------------------------------------

    metrics = {

        "test_loss": test_loss,

        "accuracy": accuracy_score(
            y,
            y_pred
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y,
            y_pred
        ),

        "macro_precision": precision_score(
            y,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "macro_recall": recall_score(
            y,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "macro_f1": f1_score(
            y,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "weighted_precision": precision_score(
            y,
            y_pred,
            average="weighted",
            zero_division=0
        ),

        "weighted_recall": recall_score(
            y,
            y_pred,
            average="weighted",
            zero_division=0
        ),

        "weighted_f1": f1_score(
            y,
            y_pred,
            average="weighted",
            zero_division=0
        ),

        "macro_specificity": float(
            np.mean(specificity)
        ),

        "kappa": cohen_kappa_score(
            y,
            y_pred
        ),

        "mcc": matthews_corrcoef(
            y,
            y_pred
        ),

        "macro_roc_auc": safe_roc_auc(
            y_bin,
            y_prob,
            average="macro"
        ),

        "micro_roc_auc": safe_roc_auc(
            y_bin,
            y_prob,
            average="micro"
        ),

        "weighted_roc_auc": safe_roc_auc(
            y_bin,
            y_prob,
            average="weighted"
        ),

        "macro_average_precision": safe_average_precision(
            y_bin,
            y_prob,
            average="macro"
        ),

        "micro_average_precision": safe_average_precision(
            y_bin,
            y_prob,
            average="micro"
        ),

        "weighted_average_precision": safe_average_precision(
            y_bin,
            y_prob,
            average="weighted"
        ),
    }

    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    report = classification_report(
        y,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    for i, name in enumerate(class_names):

        report[name]["specificity"] = float(
            specificity[i]
        )

        report[name]["roc_auc"] = float(
            per_class_auc[i]
        )

        report[name]["average_precision"] = float(
            per_class_ap[i]
        )

    pd.DataFrame(report).T.to_csv(
        out_dir / "classification_report.csv"
    )

    (out_dir / "classification_report.txt").write_text(
        classification_report(
            y,
            y_pred,
            labels=labels,
            target_names=class_names,
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # SAVE CONFUSION MATRICES
    # --------------------------------------------------------

    pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names
    ).to_csv(
        out_dir / "confusion_matrix.csv"
    )

    cm_norm = (
        cm /
        np.maximum(
            cm.sum(axis=1, keepdims=True),
            1
        )
    )

    pd.DataFrame(
        cm_norm,
        index=class_names,
        columns=class_names
    ).to_csv(
        out_dir / "confusion_matrix_normalized.csv"
    )

    draw_confusion_pair(
        cm,
        class_names,
        "Test Confusion Matrix: " + title,
        out_dir / "confusion_matrix.png"
    )

    # --------------------------------------------------------
    # ROC AND PR CURVES
    # --------------------------------------------------------

    plot_roc_pr_curves(
        y,
        y_prob,
        class_names,
        out_dir,
        title
    )

    # --------------------------------------------------------
    # SAVE METRICS
    # --------------------------------------------------------

    (out_dir / "test_metrics.json").write_text(
        json.dumps(
            {
                k: float(v)
                for k, v in metrics.items()
            },
            indent=2
        )
    )

    print(
        f"\n{title}"
        f"\n  Accuracy: {metrics['accuracy']:.4f}"
        f"\n  Macro F1: {metrics['macro_f1']:.4f}"
        f"\n  Macro ROC-AUC: {metrics['macro_roc_auc']:.4f}"
        f"\n  Macro AP: {metrics['macro_average_precision']:.4f}"
        f"\n  MCC: {metrics['mcc']:.4f}"
    )

    return metrics, report, cm, y_pred


# ============================================================
# 7. EVALUATE ALL SEEDS OF ONE MODEL
# ============================================================

def evaluate_all_seeds(
    model_label,
    folder,
    ckpt_root,
    X,
    y,
    class_names,
    meta
):

    seed_rows = []

    class_rows = []

    participant_rows = []

    cm_sum = np.zeros(
        (
            len(class_names),
            len(class_names)
        ),
        dtype=np.int64
    )

    for seed in SEEDS:

        ckpt = (
            ckpt_root /
            f"seed_{seed}" /
            "best_model.keras"
        )

        if not ckpt.exists():

            print(
                "Missing checkpoint, skipping:",
                ckpt
            )

            continue

        out_dir = (
            RESULTS_DIR /
            folder /
            f"seed_{seed}"
        )

        metrics, report, cm, y_pred = evaluate_model(
            ckpt,
            out_dir,
            f"{model_label} seed {seed}",
            X,
            y,
            class_names
        )

        seed_rows.append({
            "model": model_label,
            "seed": seed,
            **metrics
        })

        cm_sum += cm

        # Per-class results

        for c in class_names:

            class_rows.append({

                "model": model_label,

                "seed": seed,

                "class": c,

                "precision": report[c]["precision"],

                "recall": report[c]["recall"],

                "f1": report[c]["f1-score"],

                "specificity": report[c]["specificity"],

                "roc_auc": report[c]["roc_auc"],

                "average_precision": report[c][
                    "average_precision"
                ],
            })

        # Participant-level accuracy

        if (
            meta is not None
            and "participantID" in meta.columns
        ):

            correct = pd.Series(
                y_pred == y,
                index=meta.index
            )

            per_person = correct.groupby(
                meta["participantID"].values
            ).mean()

            for pid, acc in per_person.items():

                participant_rows.append({

                    "model": model_label,

                    "seed": seed,

                    "participantID": int(pid),

                    "accuracy": float(acc)
                })

    seed_table = pd.DataFrame(seed_rows)

    if not seed_table.empty:

        model_dir = RESULTS_DIR / folder

        seed_table.to_csv(
            model_dir / "three_seed_test_results.csv",
            index=False
        )

        # Combined confusion matrices

        pd.DataFrame(
            cm_sum,
            index=class_names,
            columns=class_names
        ).to_csv(
            model_dir / "confusion_matrix_all_seeds.csv"
        )

        draw_confusion_pair(
            cm_sum,
            class_names,
            f"{model_label}: All {len(seed_table)} Seeds Combined",
            model_dir / "confusion_matrix_all_seeds.png"
        )

    return {

        "seeds": seed_table,

        "classes": pd.DataFrame(class_rows),

        "cm": cm_sum,

        "participants": pd.DataFrame(
            participant_rows
        )
    }


# ============================================================
# 8. MAIN COMPARISON TABLE
# ============================================================

def make_main_table(seed_tables):

    """
    Main comparison:
        Paper GRU (WISDM)
        MLP baseline (MotionSense)
        Original GRU (MotionSense)
        Improved GRU (MotionSense)

    Saves mean and standard deviation for all metrics.
    """

    rows = []

    paper_row = {

        "Model": "GRU (Published Paper)",

        "Dataset": "WISDM",

        "Runs": "-",
    }

    for key, col in METRIC_COLUMNS:

        paper_row[f"{col} mean"] = (
            PAPER_ACCURACY_WISDM
            if key == "accuracy"
            else np.nan
        )

        paper_row[f"{col} std"] = np.nan

    rows.append(paper_row)

    for label, table in seed_tables.items():

        if table.empty:
            continue

        row = {

            "Model": label,

            "Dataset": "MotionSense",

            "Runs": len(table)
        }

        for key, col in METRIC_COLUMNS:

            mean, std = mean_std(table, key)

            row[f"{col} mean"] = mean

            row[f"{col} std"] = std

        rows.append(row)

    main = pd.DataFrame(rows)

    main.to_csv(
        FIG_DIR / "comparison_table.csv",
        index=False
    )

    # Markdown table

    columns = [
        "Model",
        "Dataset",
        "Runs"
    ]

    for _, col in METRIC_COLUMNS:

        columns.append(col)

    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |"
    ]

    for _, row in main.iterrows():

        cells = [
            str(row["Model"]),
            str(row["Dataset"]),
            str(row["Runs"])
        ]

        for _, col in METRIC_COLUMNS:

            mean = row[f"{col} mean"]

            std = row[f"{col} std"]

            if pd.isna(mean):

                value = "Not reported"

            elif pd.isna(std):

                value = f"{mean:.4f}"

            else:

                value = f"{mean:.4f} ± {std:.4f}"

            cells.append(value)

        lines.append(
            "| " + " | ".join(cells) + " |"
        )

    (FIG_DIR / "comparison_table.md").write_text(
        "\n".join(lines) + "\n"
    )

    print("\nMAIN COMPARISON TABLE")

    print("\n".join(lines))

    return main, lines


# ============================================================
# 9. DIFFERENCE TABLE
# ============================================================

def make_difference_table(
    seed_tables,
    md_lines
):

    pairs = [

        ("Original GRU", "MLP baseline"),

        ("Improved GRU", "MLP baseline"),

        ("Improved GRU", "Original GRU")
    ]

    rows = []

    for a, b in pairs:

        if (
            seed_tables[a].empty
            or seed_tables[b].empty
        ):

            continue

        rows.append({

            "comparison": f"{a} - {b}",

            "accuracy_diff": (
                seed_tables[a]["accuracy"].mean()
                - seed_tables[b]["accuracy"].mean()
            ),

            "macro_f1_diff": (
                seed_tables[a]["macro_f1"].mean()
                - seed_tables[b]["macro_f1"].mean()
            ),

            "macro_roc_auc_diff": (
                seed_tables[a]["macro_roc_auc"].mean()
                - seed_tables[b]["macro_roc_auc"].mean()
            ),

            "macro_ap_diff": (
                seed_tables[a]["macro_average_precision"].mean()
                - seed_tables[b]["macro_average_precision"].mean()
            ),
        })

    diff = pd.DataFrame(rows)

    diff.to_csv(
        FIG_DIR / "differences.csv",
        index=False
    )

    if not diff.empty:

        md_lines.extend([

            "",

            "## Differences (mean over seeds)",

            "",

            "| Comparison | Accuracy diff | Macro F1 diff | Macro ROC-AUC diff | Macro AP diff |",

            "|---|---:|---:|---:|---:|"
        ])

        for _, r in diff.iterrows():

            md_lines.append(

                f"| {r['comparison']} "
                f"| {r['accuracy_diff']:+.4f} "
                f"| {r['macro_f1_diff']:+.4f} "
                f"| {r['macro_roc_auc_diff']:+.4f} "
                f"| {r['macro_ap_diff']:+.4f} |"
            )

    (FIG_DIR / "comparison_table.md").write_text(
        "\n".join(md_lines) + "\n"
    )

    print("\nMODEL DIFFERENCES")

    print(diff.round(4).to_string(index=False))

    return diff


# ============================================================
# 10. FULL METRICS SUMMARY
# ============================================================

def make_full_seed_summary(seed_tables):

    """
    Full mean and standard deviation of all metrics.
    One row per model.
    """

    rows = []

    for model_name, table in seed_tables.items():

        if table.empty:
            continue

        row = {

            "model": model_name,

            "number_of_seeds": len(table)
        }

        for key, col in METRIC_COLUMNS:

            mean, std = mean_std(table, key)

            row[f"{key}_mean"] = mean

            row[f"{key}_std"] = std

        rows.append(row)

    summary = pd.DataFrame(rows)

    summary.to_csv(
        FIG_DIR / "all_metrics_mean_std.csv",
        index=False
    )

    print("\nFULL METRICS SUMMARY")

    print(summary.round(4).to_string(index=False))

    return summary


# ============================================================
# 11. PER-CLASS COMPARISON
# ============================================================

def make_per_class_table(class_tables):

    tables = [
        t
        for t in class_tables.values()
        if not t.empty
    ]

    if not tables:

        return pd.DataFrame()

    all_classes = pd.concat(
        tables,
        ignore_index=True
    )

    metric_cols = [
        c for c in PER_CLASS_METRICS
        if c in all_classes.columns
    ]

    mean = (
        all_classes
        .groupby(["class", "model"])[metric_cols]
        .mean()
        .round(4)
        .reset_index()
    )

    mean.to_csv(
        FIG_DIR / "per_class_comparison.csv",
        index=False
    )

    return mean


# ============================================================
# 12. PARTICIPANT COMPARISON
# ============================================================

def make_participant_table(participant_tables):

    tables = [
        t
        for t in participant_tables.values()
        if not t.empty
    ]

    if not tables:

        print(
            "Participant metadata unavailable. "
            "Participant analysis skipped."
        )

        return None

    long = pd.concat(
        tables,
        ignore_index=True
    )

    wide = (
        long
        .groupby(["participantID", "model"])["accuracy"]
        .mean()
        .unstack("model")
    )

    wide.round(4).to_csv(
        FIG_DIR / "per_participant_accuracy.csv"
    )

    return wide


# ============================================================
# 13. MOST FREQUENT CONFUSIONS
# ============================================================

def make_top_confusions(
    cms,
    class_names,
    top_k=5
):

    names = pretty(class_names)

    rows = []

    for label, cm in cms.items():

        errors = []

        for i in range(len(names)):

            for j in range(len(names)):

                if i != j and cm[i, j] > 0:

                    errors.append(
                        (cm[i, j], i, j)
                    )

        errors.sort(
            reverse=True
        )

        for count, i, j in errors[:top_k]:

            rows.append({

                "model": label,

                "true_class": names[i],

                "predicted_as": names[j],

                "count": int(count),

                "percent_of_true_class": round(
                    100 * count / cm[i].sum(),
                    2
                )
            })

    table = pd.DataFrame(rows)

    table.to_csv(
        FIG_DIR / "top_confusions.csv",
        index=False
    )

    print("\nMOST FREQUENT CLASSIFICATION ERRORS")

    if not table.empty:

        print(
            table.to_string(index=False)
        )

    return table


# ============================================================
# 14. MODEL COMPARISON PLOT
# ============================================================

def plot_model_comparison(seed_tables):

    labels = [
        k
        for k, t in seed_tables.items()
        if not t.empty
    ]

    if not labels:
        return

    x = np.arange(len(labels))

    acc = [
        mean_std(seed_tables[k], "accuracy")
        for k in labels
    ]

    f1 = [
        mean_std(seed_tables[k], "macro_f1")
        for k in labels
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        x - 0.2,
        [a[0] for a in acc],
        0.4,
        yerr=[a[1] for a in acc],
        capsize=4,
        label="Accuracy"
    )

    ax.bar(
        x + 0.2,
        [f[0] for f in f1],
        0.4,
        yerr=[f[1] for f in f1],
        capsize=4,
        label="Macro F1"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(labels)

    ax.set_ylim(0, 1.0)

    ax.set_ylabel("Score")

    ax.set_title(
        "MotionSense Test Results (Mean ± Std)"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.3
    )

    fig.tight_layout()

    fig.savefig(
        FIG_DIR / "model_comparison.png",
        dpi=150
    )

    plt.close(fig)


# ============================================================
# 15. PER-SEED ACCURACY
# ============================================================

def plot_per_seed(seed_tables):

    labels = [
        k
        for k, t in seed_tables.items()
        if not t.empty
    ]

    if not labels:
        return

    x = np.arange(len(SEEDS))

    width = 0.8 / len(labels)

    fig, ax = plt.subplots(figsize=(9, 5))

    for i, k in enumerate(labels):

        t = (
            seed_tables[k]
            .set_index("seed")
            .reindex(SEEDS)
        )

        ax.bar(
            x + i * width,
            t["accuracy"],
            width,
            label=k
        )

    ax.set_xticks(
        x + width * (len(labels) - 1) / 2
    )

    ax.set_xticklabels(
        [f"Seed {s}" for s in SEEDS]
    )

    ax.set_ylabel("Test accuracy")

    available = [
        t["accuracy"].min()
        for t in seed_tables.values()
        if not t.empty
    ]

    low = min(available)

    ax.set_ylim(
        max(0, low - 0.05),
        1.0
    )

    ax.set_title(
        "Test Accuracy of Every Run"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.3
    )

    fig.tight_layout()

    fig.savefig(
        FIG_DIR / "per_seed_accuracy.png",
        dpi=150
    )

    plt.close(fig)


# ============================================================
# 16. PER-CLASS F1 HEATMAP
# ============================================================

def plot_per_class_f1(
    per_class,
    class_names
):

    if per_class.empty:
        return

    pivot = per_class.pivot(
        index="model",
        columns="class",
        values="f1"
    )

    pivot = pivot[
        [
            c
            for c in class_names
            if c in pivot.columns
        ]
    ]

    fig, ax = plt.subplots(
        figsize=(
            9,
            1.5 + 0.8 * len(pivot)
        )
    )

    im = ax.imshow(
        pivot.values,
        cmap="YlGn",
        vmin=0,
        vmax=1,
        aspect="auto"
    )

    ax.set_xticks(
        range(pivot.shape[1])
    )

    ax.set_xticklabels(
        pretty(pivot.columns)
    )

    ax.set_yticks(
        range(pivot.shape[0])
    )

    ax.set_yticklabels(
        pivot.index
    )

    for i in range(pivot.shape[0]):

        for j in range(pivot.shape[1]):

            ax.text(
                j,
                i,
                f"{pivot.values[i, j]:.3f}",
                ha="center",
                va="center"
            )

    ax.set_title(
        "Per-Class F1 on Test Set (Mean of Seeds)"
    )

    fig.colorbar(
        im,
        ax=ax,
        label="F1-score"
    )

    fig.tight_layout()

    fig.savefig(
        FIG_DIR / "per_class_f1_heatmap.png",
        dpi=150
    )

    plt.close(fig)


# ============================================================
# 17. PARTICIPANT ACCURACY PLOT
# ============================================================

def plot_participants(wide):

    if wide is None or wide.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.boxplot(
        [
            wide[c].dropna()
            for c in wide.columns
        ],
        labels=wide.columns
    )

    ax.set_ylabel(
        "Accuracy of One Participant"
    )

    ax.set_title(
        "Test Accuracy Distribution Across Participants"
    )

    ax.grid(
        axis="y",
        alpha=0.3
    )

    fig.tight_layout()

    fig.savefig(
        FIG_DIR / "per_participant_accuracy.png",
        dpi=150
    )

    plt.close(fig)


# ============================================================
# 18. TRAINING AND VALIDATION CURVES
# ============================================================

def plot_validation_curves(seed=42):

    """
    Training and validation curves.

    These use saved histories, not the held-out test set.
    """

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5)
    )

    drawn = False

    for label, (_, root) in MODELS.items():

        hist_path = (
            root /
            f"seed_{seed}" /
            "history.json"
        )

        if not hist_path.exists():

            print(
                "Missing history:",
                hist_path
            )

            continue

        h = json.loads(
            hist_path.read_text()
        )

        # Accuracy

        if "accuracy" in h:

            axes[0].plot(
                h["accuracy"],
                label=f"{label} - Train"
            )

        if "val_accuracy" in h:

            axes[0].plot(
                h["val_accuracy"],
                linestyle="--",
                label=f"{label} - Validation"
            )

        # Loss

        if "loss" in h:

            axes[1].plot(
                h["loss"],
                label=f"{label} - Train"
            )

        if "val_loss" in h:

            axes[1].plot(
                h["val_loss"],
                linestyle="--",
                label=f"{label} - Validation"
            )

        drawn = True

    if not drawn:

        plt.close(fig)

        print(
            "No training histories found."
        )

        return

    axes[0].set_title(
        f"Training and Validation Accuracy (Seed {seed})"
    )

    axes[1].set_title(
        f"Training and Validation Loss (Seed {seed})"
    )

    for ax in axes:

        ax.set_xlabel("Epoch")

        ax.grid(alpha=0.3)

        ax.legend(fontsize=8)

    fig.tight_layout()

    fig.savefig(
        FIG_DIR / "training_validation_curves.png",
        dpi=150
    )

    plt.close(fig)


# ============================================================
# 19. MAIN
# ============================================================

def main():

    FIG_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)

    print("FINAL TEST EVALUATION")

    print("=" * 65)

    print(
        "\nWARNING: This script evaluates the held-out test set."
    )

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    X, y, class_names, meta = load_test_data()

    print(
        "\nTest windows:",
        X.shape
    )

    print(
        "Classes:",
        class_names
    )

    # --------------------------------------------------------
    # Evaluate all models and seeds
    # --------------------------------------------------------

    results = {}

    for label, (folder, ckpt_root) in MODELS.items():

        print("\n" + "=" * 65)

        print("EVALUATING:", label)

        print("=" * 65)

        results[label] = evaluate_all_seeds(
            label,
            folder,
            ckpt_root,
            X,
            y,
            class_names,
            meta
        )

    seed_tables = {

        k: r["seeds"]

        for k, r in results.items()
    }

    # --------------------------------------------------------
    # Check whether any models were evaluated
    # --------------------------------------------------------

    if all(
        table.empty
        for table in seed_tables.values()
    ):

        print(
            "\nNo checkpoints found. "
            "Train the models first."
        )

        return

    cms = {

        k: r["cm"]

        for k, r in results.items()

        if not r["seeds"].empty
    }

    # --------------------------------------------------------
    # TABLES
    # --------------------------------------------------------

    print("\n" + "=" * 65)

    print("GENERATING TABLES")

    print("=" * 65)

    _, md_lines = make_main_table(
        seed_tables
    )

    make_difference_table(
        seed_tables,
        md_lines
    )

    make_full_seed_summary(
        seed_tables
    )

    per_class = make_per_class_table({

        k: r["classes"]

        for k, r in results.items()
    })

    make_top_confusions(
        cms,
        class_names
    )

    participants = make_participant_table({

        k: r["participants"]

        for k, r in results.items()
    })

    # --------------------------------------------------------
    # PLOTS
    # --------------------------------------------------------

    print("\n" + "=" * 65)

    print("GENERATING PLOTS")

    print("=" * 65)

    plot_confusion_comparison(
        cms,
        class_names
    )

    plot_model_comparison(
        seed_tables
    )

    plot_per_seed(
        seed_tables
    )

    plot_per_class_f1(
        per_class,
        class_names
    )

    plot_participants(
        participants
    )

    plot_validation_curves(
        seed=42
    )

    # --------------------------------------------------------
    # FINISHED
    # --------------------------------------------------------

    print("\n" + "=" * 65)

    print("EVALUATION COMPLETED")

    print("=" * 65)

    print(
        "\nAll results saved in:",
        RESULTS_DIR.resolve()
    )

    print(
        "\nMain comparison table:",
        FIG_DIR / "comparison_table.csv"
    )

    print(
        "\nFull metrics summary:",
        FIG_DIR / "all_metrics_mean_std.csv"
    )

    print(
        "\nFigures directory:",
        FIG_DIR.resolve()
    )


if __name__ == "__main__":

    main()
