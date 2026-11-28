import glob
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_dataset(dataset_path, selected_features):

    activity_folders = [
        folder for folder in os.listdir(dataset_path)
        if os.path.isdir(dataset_path + "/" + folder)
    ]


    all_data = []

    for folder in activity_folders:

        csv_files = sorted(glob.glob(dataset_path + folder + "/*.csv"))

        folder_info = folder.split("_")
        activity_name = folder_info[0]
        trial_id = folder_info[1]

        folder_data = []

        for file in csv_files:

            participant_id = file.replace(dataset_path + folder + "/sub_", "")
            participant_id = participant_id.replace(".csv", "")

            participant_data = pd.read_csv(file)
            participant_data = participant_data[selected_features]
            participant_data["participantID"] = int(participant_id)
            participant_data["sample_index"] = range(len(participant_data))

            folder_data.append(participant_data)

        combined_data = pd.concat(folder_data)
        combined_data["activity"] = activity_name
        combined_data["trialID"] = int(trial_id)

        all_data.append(combined_data)

    df = pd.concat(all_data)

    return df

# ---------------------------------------------------

def split_data(dataframe, train = 0.7, valid = 0.15):

    groups = dataframe.groupby(["participantID", "activity", "trialID"])


    train_dfs = []
    valid_dfs = []
    test_dfs = []

    for combination, group_df in groups:

        train_end = int(train * len(group_df))
        valid_end = int((train + valid) * len(group_df))

        train_dfs.append(group_df.iloc[:train_end])
        valid_dfs.append(group_df.iloc[train_end:valid_end])
        test_dfs.append(group_df.iloc[valid_end:])

    train_df = pd.concat(train_dfs)
    valid_df = pd.concat(valid_dfs)
    test_df = pd.concat(test_dfs)

    return train_df, valid_df, test_df

# ---------------------------------------------------

def separate_features_labels(features, train_df, valid_df, test_df):

    x_train = train_df[features]
    y_train = train_df["activity"]

    x_val = valid_df[features]
    y_val = valid_df["activity"]

    x_test = test_df[features]
    y_test = test_df["activity"]

    return x_train, y_train, x_val, y_val, x_test, y_test

# ---------------------------------------------------

def normalize(train_df, valid_df, test_df):

    scaler = StandardScaler()

    norm_train = scaler.fit_transform(train_df)
    norm_val = scaler.transform(valid_df)
    norm_test = scaler.transform(test_df)

    return norm_train, norm_val, norm_test, scaler

# ---------------------------------------------------

def create_windows(x_train, y_train, x_val, y_val, x_test, y_test, time_step):

    def generate_windows(x, y):
        windows = []
        labels = []

        for i in range(0, len(x) - time_step + 1):
            window = x[i:i + time_step]
            window_label = y.iloc[i + time_step - 1]

            windows.append(window)
            labels.append(window_label)

        return np.array(windows), np.array(labels)

    x_train_windows, y_train_windows = generate_windows(x_train, y_train)
    x_val_windows, y_val_windows = generate_windows(x_val, y_val)
    x_test_windows, y_test_windows = generate_windows(x_test, y_test)

    return (
        x_train_windows, y_train_windows,
        x_val_windows, y_val_windows,
        x_test_windows, y_test_windows
    )

# ---------------------------------------------------

def main(dataset_path, selected_features, train_split = 0.7, valid_split = 0.15, time_step = 255):

    df = load_dataset(dataset_path, selected_features)

    train_df, valid_df, test_df = split_data(df, train_split, valid_split)

    x_train, y_train, x_val, y_val, x_test, y_test = separate_features_labels(
        selected_features, train_df, valid_df, test_df)

    x_train, x_valid, x_test, scaler = normalize(x_train, x_val, x_test)

    x_train, y_train, x_val, y_val, x_test, y_test = create_windows( x_train, y_train, x_val, y_val, x_test, y_test, time_step)

    return  x_train, y_train, x_val, y_val, x_test, y_test, scaler

# ---------------------------------------------------

def save_processed_data(x_train, y_train,
                        x_val, y_val, x_test, y_test, scaler,  OUTPUT_DIR = "../dataset/processed/"):

    # Save the normalization scaler
    joblib.dump(scaler, OUTPUT_DIR + "scaler.pkl")

    np.save(OUTPUT_DIR + "X_train.npy", x_train)
    np.save(OUTPUT_DIR + "y_train.npy", y_train)

    np.save(OUTPUT_DIR + "X_val.npy", x_val)
    np.save(OUTPUT_DIR + "y_val.npy", y_val)

    np.save(OUTPUT_DIR + "X_test.npy", x_test)
    np.save(OUTPUT_DIR + "y_test.npy", y_test)
