import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import tensorflow as tf

# -----------------------------
# Config
# -----------------------------
DATA_PATH = "data/processed/features.csv"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "gps_lstm_model.h5")
SEQ_LEN = 10
DOWNSAMPLE_FACTOR = 10
N_CLUSTERS = 20


# -----------------------------
# Helpers
# -----------------------------
def load_data(path):
    df = pd.read_csv(path)
    print(f"✅ Loaded data with shape: {df.shape}")

    # Downsample for memory safety
    df = df.iloc[::DOWNSAMPLE_FACTOR, :].reset_index(drop=True)
    print(f"⚡ Downsampled shape: {df.shape}")

    if "label" not in df.columns:
        print("⚠️ No 'label' column found. Using dummy labels (all 0).")
        df["label"] = 0

    return df


def run_clustering(df, n_clusters=N_CLUSTERS):
    coords = df[["latitude", "longitude"]].values
    coords_scaled = StandardScaler().fit_transform(coords)

    print("✅ Running MiniBatchKMeans clustering...")
    kmeans = MiniBatchKMeans(n_clusters=n_clusters, batch_size=10000, random_state=42)
    df["cluster_label"] = kmeans.fit_predict(coords_scaled)

    return df


def create_sequences(df, seq_len=SEQ_LEN):
    feature_cols = ["latitude", "longitude", "altitude", "days_since", "cluster_label"]
    scaler = StandardScaler()

    features = df[feature_cols].values
    features_scaled = scaler.fit_transform(features)

    X, y = [], []
    for i in range(len(features_scaled) - seq_len):
        X.append(features_scaled[i:i + seq_len])
        y.append(df["label"].iloc[i + seq_len])

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def build_model(input_shape):
    model = Sequential([
        LSTM(64, input_shape=input_shape, return_sequences=True),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(1, activation="sigmoid")
    ])
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
        run_eagerly=True  # ensures eager execution to avoid numpy() issues
    )
    return model


# -----------------------------
# Main Training
# -----------------------------
def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    df = load_data(DATA_PATH)
    df = run_clustering(df)

    X, y = create_sequences(df, SEQ_LEN)
    print(f"✅ Prepared sequences: X={X.shape}, y={y.shape}")

    # Load existing model or build a new one
    if os.path.exists(MODEL_PATH):
        print(f"📂 Found existing model at {MODEL_PATH}, loading it...")
        model = load_model(MODEL_PATH, compile=False)  # avoid stale compile
        model.compile(
            optimizer="adam",
            loss="binary_crossentropy",
            metrics=["accuracy"],
            run_eagerly=True
        )
    else:
        print("🛠️ Building new model...")
        model = build_model((SEQ_LEN, X.shape[2]))

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        ModelCheckpoint(MODEL_PATH, save_best_only=True)
    ]

    history = model.fit(
        X, y,
        validation_split=0.2,
        epochs=10,
        batch_size=64,
        callbacks=callbacks,
        verbose=1
    )

    print(f"✅ Training complete. Model saved at: {MODEL_PATH}")


if __name__ == "__main__":
    # Force eager execution globally
    tf.config.run_functions_eagerly(True)
    main()
