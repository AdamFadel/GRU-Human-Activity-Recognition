import json
from pathlib import Path

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from svglib.svglib import svg2rlg


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "report" / "Deep_Learning_Project_Report.pdf"
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(
    "CoverTitle", parent=styles["Title"], fontName="Helvetica-Bold",
    fontSize=24, leading=29, textColor=colors.HexColor("#0E6B78"),
    alignment=TA_CENTER, spaceAfter=16,
))
styles.add(ParagraphStyle(
    "CoverSub", parent=styles["Normal"], fontName="Helvetica",
    fontSize=11, leading=16, textColor=colors.HexColor("#425466"),
    alignment=TA_CENTER,
))
styles.add(ParagraphStyle(
    "SectionTitle", parent=styles["Heading1"], fontName="Helvetica-Bold",
    fontSize=16, leading=20, textColor=colors.HexColor("#0E6B78"),
    spaceBefore=4, spaceAfter=9,
))
styles.add(ParagraphStyle(
    "SubTitle", parent=styles["Heading2"], fontName="Helvetica-Bold",
    fontSize=11, leading=14, textColor=colors.HexColor("#17324D"),
    spaceBefore=7, spaceAfter=5,
))
styles.add(ParagraphStyle(
    "Body2", parent=styles["BodyText"], fontName="Helvetica",
    fontSize=8.8, leading=12.5, textColor=colors.HexColor("#263746"),
    spaceAfter=5,
))
styles.add(ParagraphStyle(
    "Caption", parent=styles["BodyText"], fontName="Helvetica",
    fontSize=7.5, leading=10, textColor=colors.HexColor("#4C6275"),
    alignment=TA_CENTER, spaceBefore=3, spaceAfter=6,
))


def heading(text):
    return Paragraph(text, styles["SectionTitle"])


def subheading(text):
    return Paragraph(text, styles["SubTitle"])


def body(text):
    return Paragraph(text, styles["Body2"])


def table(data, widths, compact=False):
    rows = []
    for row_index, row in enumerate(data):
        rows.append([
            Paragraph(str(cell), styles["Caption"] if row_index == 0 else styles["Body2"])
            for cell in row
        ])
    result = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    commands = [
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#BBC8D2")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0E6B78")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ]
    for row_index in range(1, len(rows)):
        if row_index % 2 == 0:
            commands.append(("BACKGROUND", (0, row_index), (-1, row_index), colors.HexColor("#EFF6F7")))
    result.setStyle(TableStyle(commands))
    return result


def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#C9D5DC"))
    canvas.line(2 * cm, 1.45 * cm, A4[0] - 2 * cm, 1.45 * cm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#697E8F"))
    canvas.drawString(2 * cm, 1.05 * cm, "MotionSense Deep Learning Project")
    canvas.drawRightString(A4[0] - 2 * cm, 1.05 * cm, f"Page {doc.page}")
    canvas.restoreState()


def png_image(relative, caption, max_width=15.8, max_height=11.8):
    path = ROOT / relative
    if not path.exists():
        return [body(f"<b>Image not found:</b> {relative}")]
    with PILImage.open(path) as image:
        width, height = image.size
    width_limit = max_width * cm
    height_limit = max_height * cm
    scale = min(width_limit / width, height_limit / height)
    image = Image(str(path), width=width * scale, height=height * scale)
    image.hAlign = "CENTER"
    return [Spacer(1, 0.12 * cm), image, Paragraph(caption, styles["Caption"]), Spacer(1, 0.12 * cm)]


def svg_image(relative, caption, max_width=15.8, max_height=11.8):
    path = ROOT / relative
    if not path.exists():
        return [body(f"<b>Image not found:</b> {relative}")]
    drawing = svg2rlg(str(path))
    scale = min(max_width * cm / drawing.width, max_height * cm / drawing.height)
    drawing.width *= scale
    drawing.height *= scale
    drawing.scale(scale, scale)
    drawing.hAlign = "CENTER"
    return [Spacer(1, 0.12 * cm), drawing, Paragraph(caption, styles["Caption"]), Spacer(1, 0.12 * cm)]


story = []

# 1. Cover
story += [
    Spacer(1, 2.2 * cm),
    Paragraph("Deep Learning Project Report", styles["CoverTitle"]),
    Paragraph("Human Activity Recognition Using a Paper-Inspired GRU", styles["CoverSub"]),
    Spacer(1, 0.9 * cm),
    table([
        ["Course", "Deep Learning"],
        ["Faculty", "Faculty of Computers and Artificial Intelligence"],
        ["Academic year / semester", "Fourth year"],
        ["Team number", "[To be entered before submission]"],
        ["Team size", "7 students"],
        ["Dataset", "MotionSense"],
    ], [5 * cm, 10.5 * cm]),
    Spacer(1, 0.8 * cm),
    Paragraph(
        "<b>Team:</b><br/>Jomana El-Saghier · Shahd Abdelhay · Adam Fadel · "
        "Abdelrahman Adel · Abdelrahman Magdy · Abdullah Tarek · Mokhtar Ahmed",
        styles["CoverSub"],
    ),
    PageBreak(),
]

# 2. Executive summary
story += [
    heading("1. Executive Summary"),
    body(
        "<b>Objective:</b> re-implement a GRU-based human activity recognition model and apply it "
        "to MotionSense, a public smartphone-sensor dataset that differs from the paper's WISDM dataset."
    ),
    subheading("Required comparison"),
    table([
        ["Model", "Dataset", "Test Accuracy", "Macro F1", "Weighted F1"],
        ["Published paper", "WISDM", "97.08%", "Not reported", "97.10% reference"],
        ["MLP baseline", "MotionSense", "94.43%", "91.50%", "94.44%"],
        ["Original GRU", "MotionSense", "97.16%", "94.63%", "97.19%"],
        ["Improved GRU", "MotionSense", "97.60%", "95.38%", "97.61%"],
    ], [3.5 * cm, 2.7 * cm, 3 * cm, 3 * cm, 3.3 * cm]),
    body(
        "The stored three-seed results show that Improved GRU exceeds the Original GRU by "
        "<b>approximately 0.44 percentage points</b> in mean test accuracy. It exceeds the MLP "
        "baseline by approximately 3.18 points."
    ),
    subheading("Main caution"),
    body(
        "WISDM and MotionSense are different datasets. The paper result is not a direct benchmark "
        "for this project's results. The MotionSense split is chronological within recordings and "
        "is not strictly subject-independent."
    ),
    *png_image("results/figures/model_comparison.png", "Figure 1 - Three-seed model performance comparison."),
    PageBreak(),
]

# 3. Paper
story += [
    heading("2. Published Paper"),
    subheading("Citation"),
    body(
        "Mohsen, S. (2023), \"Recognition of Human Activity Using GRU Deep Learning Algorithm,\" "
        "<i>Multimedia Tools and Applications</i>, 82, 47733–47749."
    ),
    body("<b>DOI:</b> https://doi.org/10.1007/s11042-023-15571-y"),
    subheading("Task and reported result"),
    body(
        "Six-class human activity recognition from smartphone sensor time-series data using WISDM. "
        "The paper reports 97.08% test accuracy."
    ),
    subheading("Paper-inspired settings"),
    table([
        ["Setting", "Project interpretation"],
        ["Architecture", "Two stacked GRU layers"],
        ["Units", "32 units per GRU"],
        ["Input", "225 time steps × 3 channels"],
        ["Output", "Dense(6), Softmax"],
        ["Optimizer", "Adam"],
        ["Learning rate", "0.0025"],
        ["Batch size", "64"],
        ["Maximum epochs", "50"],
        ["Loss", "Sparse categorical cross-entropy"],
    ], [5 * cm, 10.5 * cm]),
    body(
        "The 225-step MotionSense window is a project adaptation. Unknown implementation details "
        "are not represented as confirmed paper settings."
    ),
    PageBreak(),
]

# 4. Dataset
story += [
    heading("3. MotionSense Dataset"),
    body(
        "<b>Source:</b> https://www.kaggle.com/datasets/malekzadeh/motionsense-dataset"
    ),
    body(
        "MotionSense contains smartphone motion recordings from 24 participants performing six "
        "activities. The project uses the three user-acceleration axes."
    ),
    table([
        ["Item", "Project detail"],
        ["Activities", "Downstairs, Jogging, Sitting, Standing, Upstairs, Walking"],
        ["Features", "userAcceleration.x, userAcceleration.y, userAcceleration.z"],
        ["Sampling rate", "50 Hz"],
        ["Window", "225 samples, about 4.5 seconds"],
        ["Training", "70% chronological portion"],
        ["Validation", "15% chronological portion"],
        ["Test", "15% chronological portion"],
    ], [5 * cm, 10.5 * cm]),
    subheading("Stored processed windows"),
    table([
        ["Split", "Windows", "Tensor shape"],
        ["Training", "908,193", "(908193, 225, 3)"],
        ["Validation", "135,629", "(135629, 225, 3)"],
        ["Test", "135,788", "(135788, 225, 3)"],
    ], [5 * cm, 3.5 * cm, 7 * cm]),
    body(
        "The counts should be re-verified against the original raw data before final submission "
        "because overlap-based windowing creates many windows."
    ),
    PageBreak(),
]

# 5. Preprocessing
story += [
    heading("4. Preprocessing and Experimental Protocol"),
    body(
        "1. Load original `A_DeviceMotion_data` folders and `sub_*.csv` recordings.<br/>"
        "2. Parse participant, activity, trial, and sample order.<br/>"
        "3. Keep only the three user-acceleration axes.<br/>"
        "4. Remove invalid or non-numeric records.<br/>"
        "5. Split chronologically within participant/activity/trial sequences.<br/>"
        "6. Fit `StandardScaler` only on training rows.<br/>"
        "7. Generate 225-sample windows without crossing group or split boundaries.<br/>"
        "8. Reserve the test set for final evaluation only."
    ),
    subheading("Subject-independence limitation"),
    body(
        "The implementation is not strictly subject-independent. A participant can appear in "
        "more than one split. GroupKFold or leave-subjects-out validation is recommended."
    ),
    subheading("Reproducibility"),
    table([
        ["Control", "Value"],
        ["Seeds", "17, 42, 2026"],
        ["Batch size", "64"],
        ["Maximum epochs", "50"],
        ["Early stopping", "Validation loss, patience 10"],
        ["TensorFlow", "2.21.0"],
        ["Python", "Recorded per training run"],
    ], [5.5 * cm, 10 * cm]),
    PageBreak(),
]

# 6. Architecture
story += [
    heading("5. Model and Baseline Architecture"),
    subheading("Original GRU"),
    body("225 × 3 window → GRU(32, return sequences) → GRU(32) → Dense(6, Softmax)"),
    subheading("MLP baseline"),
    body("225 × 3 window → Flatten(675) → Dense(128, ReLU) → Dense(64, ReLU) → Dense(6, Softmax)"),
    subheading("Improved GRU"),
    body("225 × 3 window → GRU(32, return sequences) → GRU(32) → Dropout(0.20) → Dense(6, Softmax)"),
    *svg_image("original_gru_architecture.svg", "Figure 2 - Original two-layer GRU architecture."),
    PageBreak(),
]

story += [
    heading("5.1 Improved Architecture"),
    *svg_image("improved_gru_architecture.svg", "Figure 3 - Improved GRU with classifier-side Dropout(0.20)."),
    body(
        "The improvement is a modification of the original GRU, not a change to every checkpoint "
        "configuration. It uses the same preprocessing, split, seeds, batch size, and final test protocol."
    ),
    PageBreak(),
]

# 7. Results and curves
story += [
    heading("6. Three-Seed Test Results"),
    table([
        ["Model", "Test Accuracy", "Macro F1", "Weighted F1", "Test Loss"],
        ["MLP baseline", "94.43% ± 0.87", "91.50% ± 0.97", "94.44% ± 0.83", "0.2225 ± 0.0177"],
        ["Original GRU", "97.16% ± 0.84", "94.63% ± 1.38", "97.19% ± 0.82", "0.1335 ± 0.0210"],
        ["Improved GRU", "97.60% ± 0.42", "95.38% ± 0.50", "97.61% ± 0.43", "0.1269 ± 0.0218"],
    ], [3.6 * cm, 3.2 * cm, 3 * cm, 3.2 * cm, 2.5 * cm]),
    body(
        "All percentages are means over seeds 17, 42, and 2026; ± values are standard deviations "
        "reported by the project. Macro F1 and weighted F1 are shown separately."
    ),
    *png_image("results/figures/per_seed_accuracy.png", "Figure 4 - Test accuracy across the three random seeds."),
    *png_image("results/figures/training_validation_curves.png", "Figure 5 - Training and validation curves."),
    PageBreak(),
]

# 8. Confusion matrices
story += [
    heading("7. Classification and Confusion Evidence"),
    *png_image("results/figures/confusion_matrices_comparison.png", "Figure 6 - Aggregate confusion matrices for all models.", max_height=8.8),
    *png_image("results/figures/per_class_f1_heatmap.png", "Figure 7 - Per-class F1 heatmap.", max_height=7.5),
    body(
        "The aggregate matrices show most activity confusion, especially between closely related "
        "motion classes. Per-class precision, recall, F1, specificity, ROC-AUC, and average precision "
        "are available in the full evidence artifacts."
    ),
    PageBreak(),
]

# 9. Stability and per participant
story += [
    heading("8. Stability and Participant Evidence"),
    *png_image("results/figures/validation_curves_comparison.png", "Figure 8 - Validation-curve comparison.", max_height=8.5),
    *png_image("results/figures/per_participant_accuracy.png", "Figure 9 - Participant-level held-out test accuracy.", max_height=8.2),
    body(
        "Participant-level evidence is useful, but it does not prove subject-independent "
        "generalization because the current split has not excluded all participants from training."
    ),
    PageBreak(),
]

# 10. Live prediction
story += [
    heading("9. Live AI Prediction Demonstration"),
    body(
        "A real seed-17 inference was performed on test window 0: Downstairs, participant 1, "
        "trial 1, samples 1488–1712."
    ),
    table([
        ["Model", "Prediction", "Confidence", "Correct"],
        ["MLP baseline", "Walking", "99.54%", "No"],
        ["Original GRU", "Downstairs", "99.82%", "Yes"],
        ["Improved GRU", "Downstairs", "95.19%", "Yes"],
    ], [5 * cm, 4 * cm, 3.5 * cm, 3 * cm]),
    *png_image("report/prediction_evidence/live_prediction_comparison.png", "Figure 10 - Real checkpoint Softmax predictions.", max_height=7.5),
    body(
        "Confidence is an uncalibrated Softmax score, not a calibrated certainty. The separate "
        "AI Copilot retrieves repository evidence and may use local Ollama to explain the project; "
        "it does not perform the neural activity classification."
    ),
    PageBreak(),
]

# 11. Interpretation
story += [
    heading("10. Discussion and Scientific Interpretation"),
    subheading("Improvement vs. Original"),
    body("The Improved GRU shows a real gain on the saved three-seed MotionSense experiment: approximately +0.44 points in accuracy and +0.75 points in macro F1."),
    subheading("Improvement vs. Paper"),
    body("It should not be called better than the paper. Test accuracy is 0.08 points below the paper, and five-fold CV accuracy is 0.17 points below. The windowing and data differ."),
    subheading("Metric averaging"),
    body("The paper's recall/accuracy comparison is consistent with weighted averaging. Do not compare macro F1 directly with the paper's weighted metric without labeling the difference."),
    subheading("Main limitations"),
    body(
        "1. Random/window-level splitting can create near-duplicate or person-overlapping data.<br/>"
        "2. Overlapping windows may differ from the paper protocol.<br/>"
        "3. CV early stopping can be optimistic.<br/>"
        "4. The test improvement is currently supported by a single test protocol and should be repeated across seeds.<br/>"
        "5. The improved architecture changes dropout only; a controlled ablation is still useful."
    ),
    subheading("Future validation"),
    body("Run leave-subjects-out or GroupKFold validation, a dropout ablation, paired fold testing, and a multi-seed final test."),
    PageBreak(),
]

# 12. Team
story += [
    heading("11. Team Contributions"),
    table([
        ["Member", "Responsibility"],
        ["Jomana El-Saghier", "Baseline, evaluation, results, live demo"],
        ["Shahd Abdelhay", "GRU implementation, training, improvement"],
        ["Adam Fadel", "Dataset, preprocessing, repository coordination"],
        ["Abdelrahman Adel", "Paper review, methodology, discussion"],
        ["Abdelrahman Magdy", "Reproducibility, requirements, repository QA"],
        ["Abdullah Tarek", "Validation, ablation, robustness analysis"],
        ["Mokhtar Ahmed", "UI, presentation, report and visual QA"],
    ], [5.2 * cm, 10.3 * cm]),
    body(
        "Each member must commit work under their own account and be able to explain the paper, "
        "dataset, code, metrics, and prediction pipeline."
    ),
    PageBreak(),
]

# 13. Submission
story += [
    heading("12. Submission Checklist"),
    body(
        "☐ Student IDs entered  ☐ Team number entered  ☐ Academic year: Fourth year<br/>"
        "☐ Paper and dataset citations complete  ☐ Raw-data counts verified<br/>"
        "☐ Preprocessing and split documented  ☐ Test set isolated for final evaluation<br/>"
        "☐ Original, baseline, and improved models compared  ☐ Confusion matrices included<br/>"
        "☐ Per-class metrics included  ☐ Training/validation curves included<br/>"
        "☐ Cross-dataset differences explained  ☐ Subject-independent limitation addressed<br/>"
        "☐ Improvement ablation completed if claimed  ☐ Presentation slides prepared<br/>"
        "☐ Individual Git commits completed  ☐ Live demo tested"
    ),
    subheading("Key conclusion"),
    body(
        "The project provides a complete reproduction, baseline, improvement, evaluation, and "
        "interactive demo. The final submission should present the MotionSense improvement as "
        "valuable evidence, while avoiding an unsupported claim of beating the WISDM paper."
    ),
]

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
