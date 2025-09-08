import os
import pandas as pd

# Path to processed CSV files
DATA_DIR = os.path.join("data", "processed")

def load_csv_files():
    """
    Loads all CSV files from the processed folder into a single DataFrame.
    Adds 'user_id' to keep track of which user the file belongs to.
    """
    all_dfs = []
    file_count = 0

    for user_id in os.listdir(DATA_DIR):
        user_path = os.path.join(DATA_DIR, user_id)

        if not os.path.isdir(user_path):
            continue  # skip non-folders

        for file in os.listdir(user_path):
            if file.endswith(".csv"):
                file_path = os.path.join(user_path, file)

                try:
                    df = pd.read_csv(file_path)

                    # Add user_id column
                    df["user_id"] = user_id
                    df["file_name"] = file

                    all_dfs.append(df)
                    file_count += 1

                except Exception as e:
                    print(f"⚠️ Could not load {file_path}: {e}")

    if all_dfs:
        final_df = pd.concat(all_dfs, ignore_index=True)
        print(f"✅ Loaded {file_count} CSV files.")
        print(f"📊 Final shape: {final_df.shape}")
        return final_df
    else:
        print("⚠️ No CSV files found in processed folder.")
        return pd.DataFrame()


if __name__ == "__main__":
    df = load_csv_files()

    # Show a quick sample if data is loaded
    if not df.empty:
        print(df.head())
