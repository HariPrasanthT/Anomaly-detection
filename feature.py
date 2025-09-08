# src/features.py

import os
import pandas as pd
import numpy as np
from geopy.distance import geodesic

# ======== Paths ========
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROCESSED_ROOT = os.path.join(BASE_DIR, "..", "data", "processed")  # input folder with 000,001,.. CSVs
FEATURES_OUTPUT_ROOT = os.path.join(BASE_DIR, "..", "data", "features")  # output folder

# ======== Helper Functions ========
def haversine_distance(coord1, coord2):
    """Calculate distance in meters between two (lat, lon) points."""
    return geodesic(coord1, coord2).meters

def compute_features(df):
    """Compute distance, speed, time_diff, acceleration from GPS data."""
    
    # Remove invalid coordinates
    df = df[(df["latitude"].between(-90, 90)) & (df["longitude"].between(-180, 180))]
    df = df.dropna(subset=["latitude", "longitude"])

    # Ensure datetime column
    if "datetime" not in df.columns:
        if "date" in df.columns and "time" in df.columns:
            df["datetime"] = pd.to_datetime(df["date"].astype(str) + " " + df["time"].astype(str))
        else:
            raise KeyError("No 'datetime' column and cannot create from 'date' + 'time'.")

    # Sort by datetime
    df = df.sort_values("datetime").reset_index(drop=True)

    # Initialize feature columns
    df["distance_m"] = 0.0
    df["time_diff_s"] = 0.0
    df["speed_mps"] = 0.0
    df["acceleration_mps2"] = 0.0

    # Compute features row by row
    for i in range(1, len(df)):
        prev = df.iloc[i - 1]
        curr = df.iloc[i]

        # Skip invalid coordinates
        if not (-90 <= prev["latitude"] <= 90 and -90 <= curr["latitude"] <= 90):
            continue
        if not (-180 <= prev["longitude"] <= 180 and -180 <= curr["longitude"] <= 180):
            continue

        # Distance
        dist = haversine_distance(
            (prev["latitude"], prev["longitude"]),
            (curr["latitude"], curr["longitude"])
        )
        df.at[i, "distance_m"] = dist

        # Time difference in seconds
        time_diff = (curr["datetime"] - prev["datetime"]).total_seconds()
        df.at[i, "time_diff_s"] = time_diff if time_diff > 0 else np.nan

        # Speed
        df.at[i, "speed_mps"] = dist / time_diff if time_diff > 0 else np.nan

        # Acceleration
        prev_speed = df.at[i-1, "speed_mps"]
        df.at[i, "acceleration_mps2"] = (df.at[i, "speed_mps"] - prev_speed) / time_diff if time_diff > 0 else np.nan

    return df

# ======== Main Function ========
def main():
    if not os.path.exists(PROCESSED_ROOT):
        raise FileNotFoundError(f"Processed root folder not found at {PROCESSED_ROOT}")

    # Loop over all subfolders
    for subfolder in sorted(os.listdir(PROCESSED_ROOT)):
        subfolder_path = os.path.join(PROCESSED_ROOT, subfolder)
        if not os.path.isdir(subfolder_path):
            continue

        # Loop over all CSV files in subfolder
        for file in sorted(os.listdir(subfolder_path)):
            if file.endswith(".csv"):
                csv_path = os.path.join(subfolder_path, file)
                try:
                    df = pd.read_csv(csv_path)
                except Exception as e:
                    print(f"Error reading {csv_path}: {e}")
                    continue

                print(f"Processing {csv_path} ...")
                df_features = compute_features(df)

                # Save features
                save_folder = os.path.join(FEATURES_OUTPUT_ROOT, subfolder)
                os.makedirs(save_folder, exist_ok=True)
                save_path = os.path.join(save_folder, f"features_{file}")
                df_features.to_csv(save_path, index=False)
                print(f"Saved features to {save_path}")

# ======== Entry Point ========
if __name__ == "__main__":
    main()
