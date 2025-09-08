# preprocessing.py
import os
import pandas as pd

RAW_DATA_DIR = "data/processed"
CLEAN_DATA_DIR = "data/cleaned"

def preprocess_user_files():
    if not os.path.exists(CLEAN_DATA_DIR):
        os.makedirs(CLEAN_DATA_DIR)

    total_users = 0
    total_files = 0

    for user_id in sorted(os.listdir(RAW_DATA_DIR)):
        user_folder = os.path.join(RAW_DATA_DIR, user_id)
        if not os.path.isdir(user_folder):
            continue

        cleaned_user_folder = os.path.join(CLEAN_DATA_DIR, user_id)
        os.makedirs(cleaned_user_folder, exist_ok=True)

        for file in os.listdir(user_folder):
            if file.endswith(".csv"):
                csv_path = os.path.join(user_folder, file)

                try:
                    df = pd.read_csv(csv_path)

                    # 1. Drop NaN
                    df.dropna(inplace=True)

                    # 2. Ensure data types
                    df['lat'] = df['lat'].astype(float)
                    df['lon'] = df['lon'].astype(float)

                    if 'altitude' in df.columns:
                        df['altitude'] = df['altitude'].astype(float)

                    if 'days' in df.columns:
                        df['days'] = df['days'].astype(float)

                    if 'date' in df.columns and 'time' in df.columns:
                        df['timestamp'] = pd.to_datetime(df['date'] + " " + df['time'],
                                                        errors='coerce')
                        df.dropna(subset=['timestamp'], inplace=True)

                    # 3. Remove duplicates
                    df.drop_duplicates(inplace=True)

                    # 4. Optional: Remove outliers (unrealistic lat/lon)
                    df = df[(df['lat'].between(-90, 90)) & (df['lon'].between(-180, 180))]

                    # Save cleaned file
                    output_path = os.path.join(cleaned_user_folder, file)
                    df.to_csv(output_path, index=False)

                    total_files += 1

                except Exception as e:
                    print(f"Error processing {csv_path}: {e}")

        total_users += 1

    print("✅ Preprocessing completed!")
    print(f"Users cleaned: {total_users}")
    print(f"Files cleaned: {total_files}")

if __name__ == "__main__":
    preprocess_user_files()
