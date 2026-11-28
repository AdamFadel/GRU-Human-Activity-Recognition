# MotionSense Dataset

## 1. Dataset Overview

This project uses the **MotionSense dataset** for Human Activity Recognition (HAR).

The dataset contains smartphone sensor recordings collected while participants performed different physical activities.

The original dataset is obtained from Kaggle.

**Dataset source:** [MotionSense Dataset on Kaggle](https://www.kaggle.com/datasets/malekzadeh/motionsense-dataset)

## 2. Dataset Structure

The original dataset contains activity folders with individual CSV files for each participant.

The project uses the `A_DeviceMotion_data` directory.

Example structure:

```
dataset/
├── raw/
│   └── MotionSense/
│       └── A_DeviceMotion_data/
│           ├── dws_1/
│           │   ├── sub_1.csv
│           │   ├── sub_2.csv
│           │   └── ...
│           ├── wlk_1/
│           └── ...
│
├── processed/
└── README.md
```

## 3. Selected Activities

The project uses six activity classes:


| Abbreviation | Activity   |
|--------------|------------|
| dws          | Downstairs |
| ups          | Upstairs   |
| sit          | Sitting    |
| std          | Standing   |
| wlk          | Walking    |
| jog          | Jogging    |

## 4. Selected Features

Only three acceleration features are used as model inputs:


| Feature              | Description                   |
|----------------------|-------------------------------|
| `userAcceleration.x` | Acceleration along the X-axis |
| `userAcceleration.y` | Acceleration along the Y-axis |
| `userAcceleration.z` | Acceleration along the Z-axis |

The following metadata columns are also maintained during preprocessing:

* `participantID`: Identifies the participant.
* `activity`: Identifies the performed activity.
* `trialID`: Identifies the recording trial.
* `sample_index`: Preserves the sample order within each recording.

These metadata columns are used for data organization and window generation, not as model input features.

## 5. Data Preprocessing

The preprocessing pipeline performs the following operations:

1. Load and combine the CSV files.
2. Extract participant, activity, and trial information.
3. Select the three acceleration features.
4. Split the data chronologically into training, validation, and testing sets.
5. Normalize the sensor features using `StandardScaler`, fitted only on training data.
6. Generate fixed-length windows of 225 time steps.
7. Associate each window with its corresponding activity label.

### Dataset Splitting


| Split      | Percentage |
|------------|------------|
| Training   | 70%        |
| Validation | 15%        |
| Testing    | 15%        |

The splitting percentages are applied chronologically within each participant/activity/trial group.

### Window Configuration

* Window length: 225 time steps.
* Number of features: 3.
* Window duration: 4.5 seconds (at 50 Hz).
* Expected input shape: `(number_of_windows, 225, 3)`.

Windows must not cross participant, activity, trial, or data-split boundaries.

## 6. Download Instructions

1. Download the MotionSense dataset from Kaggle.
2. Extract the dataset.
3. Place the `A_DeviceMotion_data` directory inside:

```
dataset/raw/MotionSense/
```

4. Run the preprocessing pipeline to generate the prepared datasets.

## 7. Processed Data

Processed datasets are generated locally and are not committed to GitHub.

The generated files are:

```
processed/
├── X_train.npy
├── y_train.npy
├── X_val.npy
├── y_val.npy
├── X_test.npy
├── y_test.npy
└── scaler.pkl
```

The NumPy arrays contain the windowed sensor data and corresponding activity labels. The scaler stores the training-fitted normalization parameters.

## 8. Notes

* Original dataset files should remain unchanged.
* Raw and processed dataset files are excluded from Git version control.
* The preprocessing implementation is maintained in `src/preprocessing.py`.
* Refer to the project root README for overall project setup and execution instructions.
