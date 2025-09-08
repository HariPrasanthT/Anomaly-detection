import os
import pandas as pd
import numpy as np
from collections import deque
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import load_model

# === Configurations ===
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
PROCESSED_FILE = os.path.join(BASE_DIR, "data", "processed", "features.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "gps_lstm_model.h5")

SEQ_LEN = 10
CHUNK_SIZE = 100_000  # process data in chunks to save memory


def preprocess_stream(df, seq_len):
    """Convert dataframe into rolling sequences for LSTM."""
    # Convert 'time' (HH:MM:SS) → seconds since midnight
    if "time" in df.columns and df["time"].dtype == object:
        df["time"] = pd.to_timedelta(df["time"]).dt.total_seconds()

    # Select only numeric features
    numeric_cols = ["latitude", "longitude", "altitude", "days_since", "time"]
    values = df[numeric_cols].astype(float).values

    scaler = StandardScaler()
    values = scaler.fit_transform(values)

    seqs = []
    buf = deque(maxlen=seq_len)
    for row in values:
        buf.append(row)
        if len(buf) == seq_len:
            seqs.append(np.array(buf))
    return np.array(seqs)


def detect_anomalies(model, sequences, threshold=0.05):
    """Run model predictions and flag anomalies."""
    preds = model.predict(sequences, verbose=0)
    errors = np.mean(np.square(sequences[:, -1, :] - preds), axis=1)
    anomalies = errors > threshold
    return anomalies, errors


def main():
    print("🚀 Starting anomaly detection...")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"❌ Trained model not found at {MODEL_PATH}")

    print(f"✅ Loading trained model from {MODEL_PATH}")
    model = load_model(MODEL_PATH)

    if not os.path.exists(PROCESSED_FILE):
        raise FileNotFoundError(f"❌ Processed data not found at {PROCESSED_FILE}")

    reader = pd.read_csv(PROCESSED_FILE, chunksize=CHUNK_SIZE)
    chunk_idx = 0

    for chunk in reader:
        chunk_idx += 1
        print(f"\n📦 Processing chunk {chunk_idx} with {len(chunk)} rows...")

        sequences = preprocess_stream(chunk, SEQ_LEN)
        if len(sequences) == 0:
            print("⚠️ Skipping chunk, not enough data for sequences.")
            continue

        anomalies, errors = detect_anomalies(model, sequences)

        n_anomalies = np.sum(anomalies)
        print(f"🔎 Found {n_anomalies} anomalies in this chunk.")

        # Optional: Save anomaly results
        output_file = os.path.join(BASE_DIR, "data", "results", f"anomalies_chunk{chunk_idx}.csv")
        os.makedirs(os.path.dirname(output_file), exist_ok=True)

        result_df = chunk.iloc[SEQ_LEN - 1:].copy()
        result_df["reconstruction_error"] = errors
        result_df["is_anomaly"] = anomalies.astype(int)
        result_df.to_csv(output_file, index=False)

        print(f"📂 Saved results to {output_file}")


if __name__ == "__main__":
    main()
