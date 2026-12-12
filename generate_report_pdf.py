from pathlib import Path
import json
import pandas as pd

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
    Image,
)
from PIL import Image as PILImage
from svglib.svglib import svg2rlg


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "report" / "Deep_Learning_Project_Report.pdf"
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

MODEL_DIAGRAMS = []
for svg_name in ["original_gru_architecture.svg", "improved_gru_architecture.svg"]:
    svg_path = ROOT / svg_name
    if svg_path.exists():
        MODEL_DIAGRAMS.append(svg_path)

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(
    name="CoverTitle",
    parent=styles["Title"],
    fontName="Helvetica-Bold",
    fontSize=24,
    leading=29,
    textColor=colors.HexColor("#0E6B78"),
    alignment=TA_CENTER,
    spaceAfter=18,
))
styles.add(ParagraphStyle(
    name="CoverSubtitle",
    parent=styles["Normal"],
    fontName="Helvetica",
    fontSize=12,
    leading=17,
    textColor=colors.HexColor("#425466"),
    alignment=TA_CENTER,
))
styles.add(ParagraphStyle(
    name="Section",
    parent=styles["Heading1"],
    fontName="Helvetica-Bold",
    fontSize=15,
    leading=19,
    textColor=colors.HexColor("#0E6B78"),
    spaceBefore=12,
    spaceAfter=8,
))
styles.add(ParagraphStyle(
    name="Subsection",
    parent=styles["Heading2"],
    fontName="Helvetica-Bold",
    fontSize=11,
    leading=14,
    textColor=colors.HexColor("#17324D"),
    spaceBefore=8,
    spaceAfter=5,
))
styles.add(ParagraphStyle(
    name="BodyReport",
    parent=styles["BodyText"],
    fontName="Helvetica",
    fontSize=9,
    leading=13,
    textColor=colors.HexColor("#263746"),
    spaceAfter=6,
))
styles.add(ParagraphStyle(
    name="Small",
    parent=styles["BodyText"],
    fontName="Helvetica",
    fontSize=7.5,
    leading=10,
    textColor=colors.HexColor("#3C4F61"),
))


def heading(text):
    return Paragraph(text, styles["Section"])


def subheading(text):
    return Paragraph(text, styles["Subsection"])


def body(text):
    return Paragraph(text, styles["BodyReport"])


def project_image(path: Path, caption: str, max_width_cm: float = 15.8):
    if not path.exists():
        return [body(f"<b>Image unavailable:</b> {path.name}")]
    with PILImage.open(path) as image:
        width, height = image.size
    max_width = max_width_cm * cm
    max_height = 12.5 * cm
    scale = min(max_width / width, max_height / height)
    image = Image(str(path), width=width * scale, height=height * scale)
    image.hAlign = "CENTER"
    return [
        Spacer(1, 0.15 * cm),
        image,
        Paragraph(caption, styles["Small"]),
        Spacer(1, 0.25 * cm),
    ]


def project_svg(path: Path, caption: str, max_width_cm: float = 15.8):
    if not path.exists():
        return [body(f"<b>Image unavailable:</b> {path.name}")]
    drawing = svg2rlg(str(path))
    max_width = max_width_cm * cm
    max_height = 12.0 * cm
    scale = min(max_width / drawing.width, max_height / drawing.height)
    drawing.width *= scale
    drawing.height *= scale
    drawing.scale(scale, scale)
    drawing.hAlign = "CENTER"
    return [
        Spacer(1, 0.15 * cm),
        drawing,
        Paragraph(caption, styles["Small"]),
        Spacer(1, 0.25 * cm),
    ]


def table(data, widths, header=True):
    formatted = []
    for r, row in enumerate(data):
        formatted.append([
            Paragraph(str(cell), styles["Small"] if r else styles["BodyReport"])
            for cell in row
        ])
    result = Table(formatted, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#B8C6D1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        commands.extend([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0E6B78")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ])
        for r in range(1, len(data)):
            if r % 2 == 0:
                commands.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#EFF6F7")))
    result.setStyle(TableStyle(commands))
    return result


def csv_table(path: Path, max_rows: int = 30):
    if not path.exists():
        return table([["Artifact", "Status"], [path.name, "Missing"]], [11 * cm, 4.5 * cm])
    frame = pd.read_csv(path)
    frame = frame.where(pd.notnull(frame), "")
    if len(frame) > max_rows:
        frame = frame.head(max_rows)
    data = [frame.columns.tolist()] + frame.astype(str).values.tolist()
    widths = [15.5 * cm / max(1, len(frame.columns))] * len(frame.columns)
    return table(data, widths)


def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#C9D5DC"))
    canvas.line(2 * cm, 1.45 * cm, A4[0] - 2 * cm, 1.45 * cm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#697E8F"))
    canvas.drawString(2 * cm, 1.05 * cm, "MotionSense Deep Learning Project")
    canvas.drawRightString(A4[0] - 2 * cm, 1.05 * cm, f"Page {doc.page}")
    canvas.restoreState()


story = []

story.extend([
    Spacer(1, 2.2 * cm),
    Paragraph("Deep Learning Project Report", styles["CoverTitle"]),
    Paragraph("Human Activity Recognition Using a Paper-Inspired GRU", styles["CoverSubtitle"]),
    Spacer(1, 0.8 * cm),
    table([
        ["Course", "Deep Learning"],
        ["Faculty", "Faculty of Computers and Artificial Intelligence"],
        ["Team size", "7 students"],
        ["Team number", "[To be entered before submission]"],
        ["Academic year / semester", "Fourth year"],
        ["Dataset", "MotionSense"],
    ], [4.5 * cm, 11 * cm], header=False),
    Spacer(1, 0.8 * cm),
    Paragraph(
        "<b>Submitted team:</b><br/>"
        "Jomana El-Saghier · Shahd Abdelhay · Adam Fadel · Abdelrahman Adel · "
        "Abdelrahman Magdy · Abdullah Tarek · Mokhtar Ahmed",
        styles["CoverSubtitle"],
    ),
    PageBreak(),
])

story.extend([
    heading("1. Project Summary"),
    body(
        "This project re-implements a published Gated Recurrent Unit model for human activity "
        "recognition and applies it to MotionSense, a public smartphone-sensor dataset different "
        "from the paper's WISDM dataset. The required implementation includes an original stacked "
        "GRU, a course-style MLP baseline, preprocessing, fixed-seed training, held-out test evaluation, "
        "and an evidence-based discussion."
    ),
    subheading("Project objective"),
    body(
        "The objective is to classify six physical activities from three-axis smartphone acceleration "
        "data: Downstairs, Jogging, Sitting, Standing, Upstairs, and Walking."
    ),
    heading("2. Published Paper"),
    body(
        "<b>Citation:</b> Mohsen, S. (2023), “Recognition of Human Activity Using GRU Deep Learning "
        "Algorithm,” <i>Multimedia Tools and Applications</i>, 82, 47733–47749."
    ),
    body("<b>DOI:</b> https://doi.org/10.1007/s11042-023-15571-y"),
    body(
        "<b>Paper task and dataset:</b> six-class human activity recognition using WISDM. "
        "The paper reports 97.08% test accuracy. This score belongs to WISDM and is not a "
        "directly comparable result on MotionSense."
    ),
    subheading("Paper-inspired architecture"),
    table([
        ["Setting", "Project interpretation"],
        ["Main model", "Two stacked GRU layers"],
        ["GRU units", "32 units per recurrent layer"],
        ["Input", "225 time steps × 3 acceleration channels"],
        ["Output", "Dense(6) with Softmax"],
        ["Loss", "Sparse categorical cross-entropy"],
        ["Optimizer", "Adam"],
        ["Learning rate", "0.0025"],
        ["Batch size", "64"],
        ["Maximum epochs", "50"],
    ], [4.4 * cm, 11.1 * cm]),
])

story.extend([
    heading("3. MotionSense Dataset"),
    body(
        "<b>Source:</b> https://www.kaggle.com/datasets/malekzadeh/motionsense-dataset<br/>"
        "The dataset contains smartphone motion recordings from 24 participants and six activity classes."
    ),
    table([
        ["Item", "Project detail"],
        ["Selected features", "userAcceleration.x, userAcceleration.y, userAcceleration.z"],
        ["Classes", "Downstairs, Jogging, Sitting, Standing, Upstairs, Walking"],
        ["Sampling rate", "50 Hz"],
        ["Window size", "225 samples (approximately 4.5 seconds)"],
        ["Training split", "70% chronological portion"],
        ["Validation split", "15% chronological portion"],
        ["Test split", "15% chronological portion"],
    ], [5 * cm, 10.5 * cm]),
    subheading("Stored processed window counts"),
    table([
        ["Split", "Windows", "Shape"],
        ["Training", "908,193", "(908193, 225, 3)"],
        ["Validation", "135,629", "(135629, 225, 3)"],
        ["Test", "135,788", "(135788, 225, 3)"],
    ], [4.5 * cm, 4 * cm, 7 * cm]),
    body(
        "These counts should be re-verified against the original raw files before final submission "
        "because overlap-based windowing can generate a large number of windows."
    ),
])

story.extend([
    heading("4. Preprocessing and Data Integrity"),
    body(
        "1. Load original MotionSense A_DeviceMotion_data folders and sub-*.csv files.<br/>"
        "2. Parse participant, activity, trial, and sample-order information.<br/>"
        "3. Retain only the three selected acceleration axes.<br/>"
        "4. Remove invalid or non-numeric acceleration values.<br/>"
        "5. Sort each participant/activity/trial sequence chronologically.<br/>"
        "6. Split every sequence into 70% training, 15% validation, and 15% test rows.<br/>"
        "7. Fit StandardScaler only on training rows.<br/>"
        "8. Generate 225-sample windows separately inside each split and never across boundaries."
    ),
    body(
        "<b>Important limitation:</b> the implemented split is chronological within participant/activity/trial "
        "groups, but it is not strictly subject-independent. The same participant may appear in more than "
        "one split. A GroupKFold or leave-subjects-out validation is therefore recommended."
    ),
])

story.extend([
    heading("5. Model Architecture"),
    subheading("Original GRU"),
    body(
        "225 × 3 sensor window → GRU(32, return_sequences=True) → GRU(32) "
        "→ Dense(6, Softmax)"
    ),
    subheading("MLP baseline"),
    body(
        "225 × 3 sensor window → Flatten(675) → Dense(128, ReLU) → Dense(64, ReLU) "
        "→ Dense(6, Softmax)"
    ),
    subheading("Improved GRU bonus"),
    body(
        "225 × 3 sensor window → GRU(32, return_sequences=True) → GRU(32) "
        "→ Dropout(0.20) → Dense(6, Softmax)"
    ),
    body(
        "The improved model is kept in a separate implementation and compared against the original "
        "GRU using the same preprocessing and split."
    ),
    PageBreak(),
    heading("5.1 Visual Model Structures"),
])

if len(MODEL_DIAGRAMS) == 2:
    story.extend([
        subheading("Original GRU architecture"),
        *project_svg(MODEL_DIAGRAMS[0], "Figure 1 - Original stacked GRU: 32-unit recurrent layers followed by six Softmax classes."),
        subheading("Improved GRU architecture"),
        *project_svg(MODEL_DIAGRAMS[1], "Figure 2 - Improved stacked GRU with Dropout(0.20) before the six-class Softmax output."),
    ])
else:
    story.append(body("Model architecture SVG images were not found in the project root."))

story.extend([
    heading("5.2 MLP Baseline Structure"),
    body(
        "MLP input: 225 × 3 flattened sensor window → Dense(128, ReLU) → "
        "Dense(64, ReLU) → Dense(6, Softmax)."
    ),
])

story.extend([
    heading("6. Experimental Results"),
    table([
        ["Model", "Dataset", "Runs", "Accuracy", "Macro F1", "Weighted F1"],
        ["Published paper", "WISDM", "—", "97.08%", "Not reported", "97.10% reference"],
        ["MLP baseline", "MotionSense", "3", "94.43% ± 0.87 pp", "91.50% ± 0.97 pp", "94.44% ± 0.83 pp"],
        ["Original GRU", "MotionSense", "3", "97.16% ± 0.84 pp", "94.63% ± 1.38 pp", "97.19% ± 0.82 pp"],
        ["Improved GRU", "MotionSense", "3", "97.60% ± 0.42 pp", "95.38% ± 0.50 pp", "97.61% ± 0.43 pp"],
    ], [3.4 * cm, 2.5 * cm, 1.5 * cm, 3.1 * cm, 3 * cm, 3 * cm]),
    body(
        "The stored three-seed results indicate that the improved GRU raises mean test accuracy "
        "by approximately 0.44 percentage points over the original GRU and 3.18 points over the MLP baseline."
    ),
    subheading("Additional evaluation outputs"),
    body(
        "Confusion matrices, per-class precision/recall/F1, specificity, ROC-AUC, average precision, "
        "Cohen's kappa, Matthews correlation coefficient, participant-level accuracy, and training/validation curves."
    ),
    PageBreak(),
    heading("6.1 Model Comparison Figure"),
])

RESULT_FIGURES = [
    ("results/figures/model_comparison.png", "Figure 3 - Three-seed test metric comparison across the MLP baseline, Original GRU, and Improved GRU."),
    ("results/figures/confusion_matrices_comparison.png", "Figure 4 - Aggregate confusion matrices for all project models."),
    ("results/figures/per_class_f1_heatmap.png", "Figure 5 - Per-class F1-score heatmap across the six activity classes."),
    ("results/figures/training_validation_curves.png", "Figure 6 - Training and validation curve comparison."),
]
for relative_path, caption in RESULT_FIGURES:
    story.extend(project_image(ROOT / relative_path, caption))
    if relative_path != RESULT_FIGURES[-1][0]:
        story.append(PageBreak())

story.extend([
    PageBreak(),
    heading("6.2 Representative Validation and Stability Evidence"),
])
STABILITY_FIGURES = [
    ("results/figures/per_seed_accuracy.png", "Figure 7 - Test accuracy for seeds 17, 42, and 2026."),
    ("results/figures/validation_curves_comparison.png", "Figure 8 - Validation-curve comparison across model implementations."),
    ("results/figures/per_participant_accuracy.png", "Figure 9 - Participant-level held-out test accuracy."),
]
for relative_path, caption in STABILITY_FIGURES:
    story.extend(project_image(ROOT / relative_path, caption))

story.extend([
    PageBreak(),
    heading("6.3 Live AI Prediction Evidence"),
    body(
        "The app uses saved trained checkpoints to predict activity from a real 225 × 3 test window. "
        "The example below was executed against seed-17 checkpoints for the MLP baseline, Original GRU, "
        "and Improved GRU. It demonstrates the deployed inference behavior and is not a substitute "
        "for the held-out test metrics."
    ),
])
prediction_plot = ROOT / "report" / "prediction_evidence" / "live_prediction_comparison.png"
story.extend(project_image(
    prediction_plot,
    "Figure P-01 - Real checkpoint predictions for test window 0 "
    "(true label: Downstairs; participant 1; trial 1; samples 1488–1712).",
))
prediction_csv = ROOT / "report" / "prediction_evidence" / "prediction_summary.csv"
if prediction_csv.exists():
    story.append(subheading("Checkpoint Prediction Summary"))
    story.append(csv_table(prediction_csv, max_rows=10))

story.extend([
    body(
        "<b>Interpretation:</b> the Original and Improved GRU predicted Downstairs correctly; "
        "the MLP baseline predicted Walking for the same window. Confidence is an uncalibrated "
        "Softmax score and must not be interpreted as a calibrated probability of real-world safety."
    ),
    subheading("Repository-grounded AI Copilot"),
    body(
        "A separate AI Copilot retrieves relevant project source, methodology, and experiment passages "
        "and may use a local Ollama model to explain them. It does not train or modify the neural "
        "classifiers; activity prediction comes from the saved TensorFlow/Keras checkpoints."
    ),
])

story.extend([
    PageBreak(),
    heading("Appendix A - Complete Saved Visual Evidence"),
    body(
        "The following appendix includes every PNG image saved by the project: aggregate experiment "
        "figures, aggregate matrices, per-model matrices, training/loss curves, confusion matrices, "
        "ROC curves, and precision-recall curves for seeds 17, 42, and 2026."
    ),
])

ALL_PROJECT_IMAGES = sorted((ROOT / "results").glob("**/*.png"))
for index, image_path in enumerate(ALL_PROJECT_IMAGES, start=1):
    relative = image_path.relative_to(ROOT).as_posix()
    story.append(PageBreak())
    story.append(subheading(f"Evidence Image {index}: {relative}"))
    story.extend(project_image(image_path, f"Figure E-{index:02d} - {relative}", max_width_cm=15.8))

story.extend([
    PageBreak(),
    heading("Appendix B - Experiment Data Tables"),
])
DATA_TABLES = [
    ("results/three_seed_results.csv", "Validation summary for each GRU seed"),
    ("results/summary.csv", "Three-run validation mean and standard-deviation summary"),
    ("results/figures/comparison_table.csv", "Full test metric comparison"),
    ("results/figures/differences.csv", "Inter-model mean differences"),
    ("results/figures/per_class_comparison.csv", "Per-class model comparison"),
    ("results/figures/per_participant_accuracy.csv", "Participant-level accuracy"),
    ("results/figures/top_confusions.csv", "Most frequent classification errors"),
]
for index, (relative, title) in enumerate(DATA_TABLES, start=1):
    story.append(PageBreak())
    story.append(subheading(f"{title}"))
    story.append(csv_table(ROOT / relative))

story.append(PageBreak())
story.append(subheading("Per-Seed Test Metric JSON Evidence"))
test_metric_rows = [["Model", "Seed", "Test loss", "Accuracy", "Macro F1", "Weighted F1", "MCC"]]
for model_folder, model_name in [
    ("baseline", "MLP baseline"),
    ("original_gru", "Original GRU"),
    ("improved_gru", "Improved GRU"),
]:
    for seed in [17, 42, 2026]:
        metric_path = ROOT / "results" / model_folder / f"seed_{seed}" / "test_metrics.json"
        if metric_path.exists():
            metrics = json.loads(metric_path.read_text(encoding="utf-8"))
            test_metric_rows.append([
                model_name,
                str(seed),
                f"{float(metrics.get('test_loss', 0)):.4f}",
                f"{float(metrics.get('accuracy', 0))*100:.2f}%",
                f"{float(metrics.get('macro_f1', 0))*100:.2f}%",
                f"{float(metrics.get('weighted_f1', 0))*100:.2f}%",
                f"{float(metrics.get('mcc', 0))*100:.2f}",
            ])
story.append(table(test_metric_rows, [3.2 * cm, 1.5 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2.4 * cm, 1.8 * cm]))

story.append(PageBreak())
story.append(subheading("Live Prediction JSON Evidence"))
prediction_json = ROOT / "report" / "prediction_evidence" / "prediction_example.json"
if prediction_json.exists():
    prediction_data = json.loads(prediction_json.read_text(encoding="utf-8"))
    prediction_rows = [["Item", "Value"]]
    for key in ["window_index", "true_activity", "participant", "trial", "start_sample", "end_sample"]:
        prediction_rows.append([key, str(prediction_data.get(key, ""))])
    for model_name, model_data in prediction_data.get("models", {}).items():
        prediction_rows.append([f"{model_name} prediction", str(model_data.get("prediction", ""))])
        prediction_rows.append([f"{model_name} confidence", f"{float(model_data.get('confidence', 0))*100:.2f}%"])
    story.append(table(prediction_rows, [5.5 * cm, 10 * cm]))

story.extend([
    PageBreak(),
    heading("Appendix C - Per-Seed Classification Evidence"),
])
for model_folder, model_name in [
    ("baseline", "MLP baseline"),
    ("original_gru", "Original GRU"),
    ("improved_gru", "Improved GRU"),
]:
    for seed in [17, 42, 2026]:
        seed_dir = ROOT / "results" / model_folder / f"seed_{seed}"
        story.append(PageBreak())
        story.append(subheading(f"{model_name} - Seed {seed} Classification Report"))
        report_csv = seed_dir / "classification_report.csv"
        story.append(csv_table(report_csv, max_rows=20))

        story.append(Spacer(1, 0.25 * cm))
        story.append(subheading("Confusion Matrix"))
        story.append(csv_table(seed_dir / "confusion_matrix.csv", max_rows=20))

        story.append(Spacer(1, 0.25 * cm))
        story.append(subheading("Normalized Confusion Matrix"))
        story.append(csv_table(seed_dir / "confusion_matrix_normalized.csv", max_rows=20))

story.extend([
    PageBreak(),
    heading("Appendix D - Aggregate Confusion Matrices"),
])
for model_folder, model_name in [
    ("baseline", "MLP baseline"),
    ("original_gru", "Original GRU"),
    ("improved_gru", "Improved GRU"),
]:
    model_dir = ROOT / "results" / model_folder
    story.append(PageBreak())
    story.append(subheading(f"{model_name} - Aggregate Counts"))
    story.append(csv_table(model_dir / "confusion_matrix_all_seeds.csv", max_rows=20))

story.extend([
    PageBreak(),
    heading("Appendix E - Preprocessing and Runtime Evidence"),
])
story.append(subheading("Preprocessing Summary"))
import json
summary_path = ROOT / "dataset" / "processed_gru" / "preprocessing_summary.json"
if summary_path.exists():
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    preprocessing_rows = [
        ["Item", "Value"],
        ["Features", ", ".join(summary.get("features", []))],
        ["Window size", str(summary.get("window_size"))],
        ["Sampling rate", f"{summary.get('sampling_hz')} Hz"],
        ["Window duration", f"{summary.get('window_seconds')} seconds"],
        ["Split method", summary.get("split_method", "")],
        ["Scaler fit", summary.get("scaler_fit", "")],
    ]
    for split_name, split_data in summary.get("counts", {}).items():
        preprocessing_rows.append([
            f"{split_name.title()} split",
            f"{split_data.get('windows')} windows; {split_data.get('X_shape')}; classes: {split_data.get('class_counts')}",
        ])
    story.append(table(preprocessing_rows, [4.5 * cm, 11 * cm]))

story.append(Spacer(1, 0.5 * cm))
story.append(subheading("Selected Package Evidence"))
package_path = ROOT / "results" / "package_versions.txt"
if package_path.exists():
    selected_packages = []
    wanted = {
        "tensorflow", "keras", "numpy", "pandas", "scikit-learn",
        "streamlit", "plotly", "matplotlib", "joblib", "reportlab", "svglib",
    }
    for line in package_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        name = line.split("==", 1)[0].lower()
        if name in wanted:
            selected_packages.append(line)
    package_rows = [["Package / version"]]
    for line in selected_packages:
        package_rows.append([line])
    story.append(table(package_rows, [15.5 * cm]))

story.append(PageBreak())
story.append(subheading("Appendix F - Remaining Per-Seed Metric Tables"))
for model_folder, model_name in [
    ("original_gru", "Original GRU"),
    ("improved_gru", "Improved GRU"),
]:
    for seed in [17, 42, 2026]:
        seed_dir = ROOT / "results" / model_folder / f"seed_{seed}"
        for csv_name, title in [
            ("average_precision_per_class.csv", "Average Precision per Class"),
            ("roc_auc_per_class.csv", "ROC-AUC per Class"),
            ("epoch_history.csv", "Epoch History"),
        ]:
            story.append(PageBreak())
            story.append(subheading(f"{model_name} - Seed {seed} - {title}"))
            story.append(csv_table(seed_dir / csv_name, max_rows=40))

story.extend([
    heading("7. Interpretation and Limitations"),
    subheading("Cross-dataset comparison"),
    body(
        "WISDM and MotionSense differ in participants, sensors, sampling conditions, activity execution, "
        "and window construction. A MotionSense score must not be described as a direct reproduction of "
        "the paper's WISDM score."
    ),
    subheading("Weighted versus macro metrics"),
    body(
        "The paper's recall and accuracy are nearly identical, which is consistent with weighted averaging "
        "in its reporting context. Macro F1 is not interchangeable with weighted F1."
    ),
    subheading("Subject independence"),
    body(
        "Random or chronological window splits can allow the same participant to appear in training and test "
        "data. This can overestimate generalization to unseen users."
    ),
    subheading("Improvement evidence"),
    body(
        "The improvement currently changes a classifier-side dropout rate. A controlled ablation, subject-independent "
        "validation, paired statistical testing, and repeated test seeds would strengthen the claim."
    ),
])

story.extend([
    heading("8. Bonus: Improvement and Streamlit Demo"),
    subheading("Model improvement"),
    body(
        "Completed: separate original/improved implementations, shared split and preprocessing, three random "
        "seeds, validation-based early stopping, test-only final evaluation, and mean/standard-deviation reporting."
    ),
    body(
        "Before a strong public claim, add a dropout-only ablation, report fold-level variance, and run a "
        "subject-independent evaluation. Do not claim that the project beat the paper unless both models are "
        "also evaluated on WISDM using a fair documented protocol."
    ),
    subheading("Streamlit demo"),
    body(
        "The UI provides an overview dashboard, results and explainability, sensor exploration, live prediction, "
        "an AI Copilot, methodology documentation, and this project report. The demo must apply the saved "
        "scaler and label encoder and clearly state that it is educational rather than safety-critical."
    ),
])

story.extend([
    heading("9. Balanced Team Contributions"),
    table([
        ["Member", "Responsibility", "Principal evidence"],
        ["Jomana El-Saghier", "MLP baseline, evaluation, demo", "baseline.py, evaluation.py, streamlit_app.py"],
        ["Shahd Abdelhay", "GRU implementation and training", "model.py, improved_model.py, train.py"],
        ["Adam Fadel", "Dataset and preprocessing", "preprocessing.py, dataset documentation"],
        ["Abdelrahman Adel", "Paper and methodology review", "citation, settings, research discussion"],
        ["Abdelrahman Magdy", "Reproducibility and repository", "README, requirements, scripts, Git evidence"],
        ["Abdullah Tarek", "Robustness and validation", "ablation, CV, subject-independent analysis"],
        ["Mokhtar Ahmed", "UI and presentation quality", "demo, presentation, report consistency"],
    ], [3.3 * cm, 5.2 * cm, 7 * cm]),
    body(
        "Every member must add individual Git commits and be able to explain and modify any part of the "
        "paper, data, code, or results during the discussion."
    ),
])

story.extend([
    heading("10. Submission Checklist"),
    body(
        "☐ Names and student IDs completed  ☐ Team number and course details entered<br/>"
        "☐ Paper, MotionSense, and split sizes verified  ☐ Random seeds and package versions recorded<br/>"
        "☐ Test set used only once  ☐ Confusion matrix and per-class metrics included<br/>"
        "☐ Training/validation curves included  ☐ Dataset differences discussed<br/>"
        "☐ Subject-independent limitation addressed  ☐ Improvement ablation completed if claimed<br/>"
        "☐ Individual Git commits completed  ☐ Presentation and live demo prepared"
    ),
    Spacer(1, 1 * cm),
    heading("References"),
    body(
        "1. Mohsen, S. (2023). Recognition of Human Activity Using GRU Deep Learning Algorithm. "
        "<i>Multimedia Tools and Applications</i>, 82, 47733–47749.<br/>"
        "2. Malekzadeh, M., Clegg, R. G., Cavallaro, A., & Haddadi, H. (2019). "
        "Mobile Sensor Data Anonymization. IoTDI '19.<br/>"
        "3. MotionSense Dataset: https://www.kaggle.com/datasets/malekzadeh/motionsense-dataset"
    ),
])

document = SimpleDocTemplate(
    str(OUTPUT),
    pagesize=A4,
    rightMargin=1.8 * cm,
    leftMargin=1.8 * cm,
    topMargin=1.8 * cm,
    bottomMargin=1.8 * cm,
    title="Deep Learning Project Report",
    author="MotionSense Project Team",
)
document.build(story, onFirstPage=footer, onLaterPages=footer)
print(OUTPUT)
