# src/visualize.py
"""
Visualization script for GPS anomaly detection results.
Plots longitude vs. latitude with anomalies highlighted.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

# Paths
RESULTS_DIR = os.path.join("data", "results")
OUTPUT_DIR = os.path.join("data", "plots")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def visualize_anomalies(file_path: str, save_plot: bool = True):
    """Visualize anomalies from a single CSV file."""
    try:
        df = pd.read_csv(file_path)

        if "longitude" not in df.columns or "latitude" not in df.columns:
            print(f"⚠️ Skipping {file_path}, no GPS columns found.")
            return

        if "anomaly" not in df.columns:
            print(f"⚠️ Skipping {file_path}, no 'anomaly' column found.")
            return

        # Scatter plot
        plt.figure(figsize=(10, 6))
        scatter = plt.scatter(
            df["longitude"],
            df["latitude"],
            c=df["anomaly"],
            cmap="coolwarm",
            s=5,
            alpha=0.7,
        )
        plt.xlabel("Longitude")
        plt.ylabel("Latitude")
        plt.title(f"Anomaly Visualization: {os.path.basename(file_path)}")
        plt.colorbar(scatter, label="Anomaly (1 = anomaly, 0 = normal)")

        # Save or show
        if save_plot:
            out_file = os.path.join(
                OUTPUT_DIR, os.path.basename(file_path).replace(".csv", ".png")
            )
            plt.savefig(out_file, dpi=200, bbox_inches="tight")
            print(f"📊 Saved plot to {out_file}")
        else:
            plt.show()

        plt.close()

    except Exception as e:
        print(f"❌ Error processing {file_path}: {e}")


def main():
    print("🚀 Starting anomaly visualization...")

    # Process all anomaly CSVs
    for file_name in sorted(os.listdir(RESULTS_DIR)):
        if file_name.startswith("anomalies_chunk") and file_name.endswith(".csv"):
            file_path = os.path.join(RESULTS_DIR, file_name)
            visualize_anomalies(file_path)

    print("✅ Visualization complete.")


if __name__ == "__main__":
    main()
