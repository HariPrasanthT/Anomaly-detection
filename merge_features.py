import os
import pandas as pd

# Base directories
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
OUTPUT_FILE = os.path.join(PROCESSED_DIR, "features.csv")

def merge_processed_csvs():
    all_dfs = []

    # Walk through all subfolders and collect CSVs
    for root, _, files in os.walk(PROCESSED_DIR):
        for file in files:
            if file.endswith(".csv") and file != "features.csv":  # avoid re-merging the output
                file_path = os.path.join(root, file)
                try:
                    df = pd.read_csv(file_path)
                    all_dfs.append(df)
                except Exception as e:
                    print(f"❌ Error reading {file_path}: {e}")

    # Merge all into one
    if all_dfs:
        df_all = pd.concat(all_dfs, ignore_index=True)
        os.makedirs(PROCESSED_DIR, exist_ok=True)  # make sure folder exists
        df_all.to_csv(OUTPUT_FILE, index=False)
        print(f"✅ Merged {len(all_dfs)} files into {OUTPUT_FILE}")
    else:
        print("⚠️ No CSV files found in processed directory.")

if __name__ == "__main__":
    merge_processed_csvs()
