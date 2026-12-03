"""
Additive, boundary-safe MotionSense preprocessing for the GRU experiments.
This module does not modify the original Task 1 src/preprocessing.py.
It reads the original MotionSense folder structure and creates 225-step windows
that never cross participant/activity/trial or chronological split boundaries.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

FEATURES = ["userAcceleration.x", "userAcceleration.y", "userAcceleration.z"]
ACTIVITY_MAP = {
    "dws": "Downstairs", "ups": "Upstairs", "sit": "Sitting",
    "std": "Standing", "wlk": "Walking", "jog": "Jogging",
}
WINDOW_SIZE = 225
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
SEED = 42


def _parse_folder(folder_name: str) -> Tuple[str, int]:
    # Expected names such as dws_1, ups_2, sit_1.
    match = re.fullmatch(r"([A-Za-z]+)_(\d+)", folder_name)
    if not match:
        raise ValueError(f"Unexpected MotionSense activity folder: {folder_name}")
    activity, trial = match.group(1).lower(), int(match.group(2))
    if activity not in ACTIVITY_MAP:
        raise ValueError(f"Unknown activity code '{activity}' in {folder_name}")
    return activity, trial


def load_motion_sense(raw_root: Path) -> pd.DataFrame:
    """Load A_DeviceMotion_data directory containing activity_trial/sub_*.csv."""
    if not raw_root.exists():
        raise FileNotFoundError(f"Raw dataset directory does not exist: {raw_root}")
    rows: List[pd.DataFrame] = []
    for folder in sorted(p for p in raw_root.iterdir() if p.is_dir()):
        activity, trial = _parse_folder(folder.name)
        for csv_path in sorted(folder.glob("sub_*.csv")):
            match = re.search(r"sub_(\d+)\.csv$", csv_path.name)
            if not match:
                continue
            participant = int(match.group(1))
            frame = pd.read_csv(csv_path)
            missing = [c for c in FEATURES if c not in frame.columns]
            if missing:
                raise ValueError(f"{csv_path} is missing columns: {missing}")
            part = frame[FEATURES].copy()
            part = part.apply(pd.to_numeric, errors="coerce")
            part["participantID"] = participant
            part["activity"] = activity
            part["trialID"] = trial
            part["sample_index"] = np.arange(len(part), dtype=np.int64)
            rows.append(part)
    if not rows:
        raise RuntimeError(f"No sub_*.csv files found under {raw_root}")
    data = pd.concat(rows, ignore_index=True)
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES)
    return data


def _split_one_group(group: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Chronological split within one participant/activity/trial sequence."""
    group = group.sort_values("sample_index").reset_index(drop=True)
    n = len(group)
    a = int(n * TRAIN_RATIO)
    b = int(n * (TRAIN_RATIO + VAL_RATIO))
    return {"train": group.iloc[:a].copy(),
            "val": group.iloc[a:b].copy(),
            "test": group.iloc[b:].copy()}


def _make_windows(group_frames: List[pd.DataFrame], scaler: StandardScaler,
                  label_encoder: LabelEncoder, window_size: int):
    xs, ys, meta = [], [], []
    for frame in group_frames:
        if len(frame) < window_size:
            continue
        raw = frame[FEATURES].to_numpy(dtype=np.float32)
        scaled = scaler.transform(raw).astype(np.float32)
        activity = str(frame["activity"].iloc[0])
        label = int(label_encoder.transform([activity])[0])
        # A single activity/trial/participant is guaranteed by each frame.
        for start in range(0, len(scaled) - window_size + 1):
            end = start + window_size
            xs.append(scaled[start:end])
            ys.append(label)
            meta.append({
                "participantID": int(frame["participantID"].iloc[0]),
                "activity": activity,
                "trialID": int(frame["trialID"].iloc[0]),
                "start_sample": int(frame["sample_index"].iloc[start]),
                "end_sample": int(frame["sample_index"].iloc[end - 1]),
            })
    if not xs:
        return (np.empty((0, window_size, len(FEATURES)), dtype=np.float32),
                np.empty((0,), dtype=np.int64), [])
    return np.stack(xs), np.asarray(ys, dtype=np.int64), meta


def prepare(raw_root: Path, output_dir: Path, window_size: int = WINDOW_SIZE):
    data = load_motion_sense(raw_root)
    split_groups = {"train": [], "val": [], "test": []}
    group_cols = ["participantID", "activity", "trialID"]
    for _, group in data.groupby(group_cols, sort=True):
        parts = _split_one_group(group)
        for split_name in split_groups:
            if not parts[split_name].empty:
                split_groups[split_name].append(parts[split_name])

    train_rows = pd.concat(split_groups["train"], ignore_index=True)
    # Fit scaler ONLY on training rows.
    scaler = StandardScaler()
    scaler.fit(train_rows[FEATURES].to_numpy(dtype=np.float64))

    # Fixed class order gives stable class IDs across runs and artifacts.
    classes = sorted(data["activity"].unique().tolist())
    expected = sorted(ACTIVITY_MAP.keys())
    if classes != expected:
        raise ValueError(f"Expected all six activities {expected}; found {classes}")
    label_encoder = LabelEncoder()
    label_encoder.fit(classes)

    arrays = {}
    metadata = {}
    for split_name, groups in split_groups.items():
        X, y, meta = _make_windows(groups, scaler, label_encoder, window_size)
        if len(X) == 0:
            raise RuntimeError(f"No windows generated for {split_name}; check raw data and split lengths.")
        if X.shape[1:] != (window_size, 3):
            raise AssertionError(f"Unexpected {split_name} shape: {X.shape}")
        if not np.isfinite(X).all():
            raise ValueError(f"Non-finite values in {split_name} windows.")
        arrays[split_name] = (X, y)
        metadata[split_name] = meta

    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, (X, y) in arrays.items():
        np.save(output_dir / f"X_{split_name}.npy", X)
        np.save(output_dir / f"y_{split_name}.npy", y)
        pd.DataFrame(metadata[split_name]).to_csv(output_dir / f"{split_name}_window_metadata.csv", index=False)

    joblib.dump(scaler, output_dir / "scaler.joblib")
    joblib.dump(label_encoder, output_dir / "label_encoder.joblib")
    summary = {
        "features": FEATURES, "window_size": window_size,
        "class_names": label_encoder.classes_.tolist(),
        "class_to_index": {c: int(i) for i, c in enumerate(label_encoder.classes_)},
        "sampling_hz": 50, "window_seconds": window_size / 50.0,
        "split_method": "chronological within participantID/activity/trialID; windows generated separately per group and split",
        "scaler_fit": "training rows only",
        "counts": {k: {"windows": int(len(v[1])),
                       "class_counts": {str(int(c)): int((v[1] == c).sum()) for c in np.unique(v[1])},
                       "X_shape": list(v[0].shape), "y_shape": list(v[1].shape)}
                   for k, v in arrays.items()}
    }
    (output_dir / "preprocessing_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True,
                        help="Path ending in A_DeviceMotion_data")
    parser.add_argument("--output-dir", type=Path, default=Path("dataset/processed_gru"))
    parser.add_argument("--window-size", type=int, default=WINDOW_SIZE)
    args = parser.parse_args()
    prepare(args.raw_root, args.output_dir, args.window_size)


if __name__ == "__main__":
    main()
