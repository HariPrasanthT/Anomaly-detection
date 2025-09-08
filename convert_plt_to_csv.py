import os
import pandas as pd
from pathlib import Path

# Define base paths
RAW_DATA_DIR = Path("Geolife Trajectories 1.3\Geolife Trajectories 1.3\Data")       # your input folder
PROCESSED_DATA_DIR = Path("data/processed")  # output folder
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

# Columns according to Geolife .plt format (skip first 6 header lines)
COLUMNS = [
    "latitude", "longitude", "unused", "altitude",
    "days_since", "date", "time"
]

def convert_plt_to_csv():
    user_count = 0
    file_count = 0

    # Loop through user folders (000 → 181)
    for user_folder in sorted(RAW_DATA_DIR.glob("*")):
        if not user_folder.is_dir():
            continue

        user_id = user_folder.name
        trajectory_path = user_folder / "Trajectory"
        if not trajectory_path.exists():
            continue

        # Create output folder for this user
        output_folder = PROCESSED_DATA_DIR / user_id
        output_folder.mkdir(parents=True, exist_ok=True)

        # Loop through all .plt files
        for i, plt_file in enumerate(sorted(trajectory_path.glob("*.plt"))):
            try:
                # Read the PLT file (skip first 6 rows of metadata)
                df = pd.read_csv(
                    plt_file,
                    skiprows=6,
                    header=None,
                    names=COLUMNS
                )

                # Build output filename
                output_file = output_folder / f"trajectory_{i}.csv"

                # Save CSV
                df.to_csv(output_file, index=False)

                file_count += 1
                print(f"✅ Saved {output_file}")
            except Exception as e:
                print(f"❌ Error with {plt_file}: {e}")

        user_count += 1

    print(f"\n🎉 Conversion completed!")
    print(f"Users processed: {user_count}")
    print(f"Files converted: {file_count}")

if __name__ == "__main__":
    convert_plt_to_csv()
