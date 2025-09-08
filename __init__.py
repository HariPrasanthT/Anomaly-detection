"""
data_loader.py
--------------
Module for loading GPS trajectory data (PLT format) from Geolife dataset.
"""

import os
import pandas as pd
from typing import List


class DataLoader:
    def __init__(self, raw_data_path: str = "Geolife Trajectories 1.3/Data"):
        """
        Initialize DataLoader with path to Geolife raw data directory.

        Args:
            raw_data_path (str): Path to Geolife dataset root.
        """
        self.raw_data_path = raw_data_path

    def list_files(self, extension: str = ".plt") -> List[str]:
        """
        Recursively list all files with given extension inside raw_data_path.

        Args:
            extension (str): File extension to search (default: .plt)

        Returns:
            List[str]: List of file paths
        """
        all_files = []
        for root, _, files in os.walk(self.raw_data_path):
            for f in files:
                if f.endswith(extension):
                    all_files.append(os.path.join(root, f))
        return all_files

    def load_plt(self, file_path: str) -> pd.DataFrame:
        """
        Load a single PLT trajectory file into a DataFrame.

        PLT format columns: latitude, longitude, 0, altitude, days, date, time

        Args:
            file_path (str): Path to .plt file

        Returns:
            pd.DataFrame
        """
        try:
            df = pd.read_csv(
                file_path,
                skiprows=6,  # Skip header lines
                header=None,
                names=["lat", "lon", "unused", "altitude", "days", "date", "time"]
            )
            df["file"] = os.path.basename(file_path)  # track which file
            return df
        except Exception as e:
            print(f"[ERROR] Could not load {file_path}: {e}")
            return pd.DataFrame()

    def load_all_plt(self) -> pd.DataFrame:
        """
        Load and combine all PLT files into a single DataFrame.

        Returns:
            pd.DataFrame
        """
        files = self.list_files(".plt")
        print(f"🔹 Found {len(files)} PLT files")

        df_list = []
        for file in files:
            df = self.load_plt(file)
            if not df.empty:
                df_list.append(df)

        if df_list:
            combined = pd.concat(df_list, ignore_index=True)
            print(f"✅ Loaded {len(combined)} GPS points from {len(files)} files")
            return combined
        else:
            print("⚠️ No PLT files loaded")
            return pd.DataFrame()


if __name__ == "__main__":
    loader = DataLoader()

    print("\n🔹 Loading PLT trajectory files...")
    df = loader.load_all_plt()

    if not df.empty:
        print("\nSample data:")
        print(df.head())
import json
import pandas as pd