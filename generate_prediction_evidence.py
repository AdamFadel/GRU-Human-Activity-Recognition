import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dataset" / "processed_gru"
OUTPUT_DIR = ROOT / "report" / "prediction_evidence"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ACTIVITY_NAMES = {
    "dws": "Downstairs",
    "jog": "Jogging",
    "sit": "Sitting",
    "std": "Standing",
    "ups": "Upstairs",
    "wlk": "Walking",
}
ACTIVITY_COLORS = {
    "Downstairs": "#f59e0b",
    "Jogging": "#f97316",
    "Sitting": "#38bdf8",
    "Standing": "#a78bfa",
    "Upstairs": "#22c55e",
    "Walking": "#14b8a6",
}


def load_checkpoint(checkpoint: Path):
    Dense = tf.keras.layers.Dense
    original_from_config = Dense.from_config
    descriptor = Dense.__dict__.get("from_config")
    try:
        Dense.from_config = classmethod(
            lambda cls, config: original_from_config.__func__(
                cls,
                {key: value for key, value in config.items() if key != "quantization_config"},
            )
        )
        return tf.keras.models.load_model(checkpoint, compile=False)
    finally:
        if descriptor is None:
            del Dense.from_config
        else:
            Dense.from_config = descriptor

X_test = np.load(DATA_DIR / "X_test.npy").astype("float32")
y_test = np.load(DATA_DIR / "y_test.npy").astype("int64")
encoder = joblib.load(DATA_DIR / "label_encoder.joblib")
metadata = pd.read_csv(DATA_DIR / "test_window_metadata.csv")

window_index = 0
true_code = str(encoder.inverse_transform([int(y_test[window_index])])[0])
true_activity = ACTIVITY_NAMES[true_code]
class_names = [ACTIVITY_NAMES[str(code)] for code in encoder.classes_.tolist()]
row = metadata.iloc[window_index]

evidence = {
    "window_index": window_index,
    "true_activity": true_activity,
    "participant": int(row["participantID"]),
    "trial": int(row["trialID"]),
    "start_sample": int(row["start_sample"]),
    "end_sample": int(row["end_sample"]),
    "models": {},
}

model_specs = [
    ("MLP baseline", "baseline"),
    ("Original GRU", "original_gru"),
    ("Improved GRU", "improved_gru"),
]

fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
summary_rows = []

for ax, (model_name, folder) in zip(axes, model_specs):
    checkpoint = ROOT / "results" / folder / "seed_17" / "best_model.keras"
    model = load_checkpoint(checkpoint)
    probabilities = np.asarray(model.predict(X_test[window_index:window_index + 1], verbose=0)[0], dtype=float)
    probabilities = probabilities / probabilities.sum()
    winner = int(np.argmax(probabilities))
    predicted_activity = class_names[winner]
    evidence["models"][model_name] = {
        "prediction": predicted_activity,
        "confidence": float(probabilities[winner]),
        "probabilities": {
            class_names[index]: float(probabilities[index])
            for index in range(len(class_names))
        },
    }
    summary_rows.append({
        "model": model_name,
        "true_activity": true_activity,
        "predicted_activity": predicted_activity,
        "confidence_percent": round(float(probabilities[winner]) * 100, 2),
        "checkpoint": "seed_17",
    })
    ax.barh(
        class_names,
        probabilities * 100,
        color=[ACTIVITY_COLORS[name] for name in class_names],
    )
    ax.set_xlim(0, 100)
    ax.set_xlabel("Probability (%)")
    ax.set_title(f"{model_name}: {predicted_activity}")
    ax.grid(axis="x", alpha=0.25)

fig.suptitle(
    f"Live checkpoint prediction evidence | True label: {true_activity}",
    fontsize=14,
    fontweight="bold",
)
plt.tight_layout()
evidence_plot = OUTPUT_DIR / "live_prediction_comparison.png"
plt.savefig(evidence_plot, dpi=180, bbox_inches="tight")
plt.close()

(OUTPUT_DIR / "prediction_example.json").write_text(
    json.dumps(evidence, indent=2),
    encoding="utf-8",
)
pd.DataFrame(summary_rows).to_csv(
    OUTPUT_DIR / "prediction_summary.csv",
    index=False,
)
print(json.dumps(evidence, indent=2))
