# src/evaluate.py

import os
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

# Paths
DATA_PATH = os.path.join("data", "processed", "features.csv")
MODEL_PATH = os.path.join("models", "gps_lstm_model.h5")

# Parameters
SEQ_LEN = 10

def create_sequences(values, labels, seq_len):
    """Convert values/labels into sequence windows for LSTM."""
    X, y = [], []
    for i in range(len(values) - seq_len):
        X.append(values[i : i + seq_len])
        y.append(labels[i + seq_len])
    return np.array(X), np.array(y)

def main():
    print("🚀 Starting model evaluation...")

    # ✅ Load dataset
    df = pd.read_csv(DATA_PATH)
    print(f"✅ Loaded data with shape: {df.shape}")

    # ✅ Handle missing 'label' column (dummy labels = 0)
    if "label" not in df.columns:
        print("⚠️ No 'label' column found. Using dummy labels (all 0).")
        df["label"] = 0

    # ✅ Select numeric features only
    features = df.select_dtypes(include=[np.number]).drop(columns=["label"])
    labels = df["label"].values

    # ✅ Normalize
    scaler = StandardScaler()
    values = scaler.fit_transform(features)

    # ✅ Create sequences
    X, y = create_sequences(values, labels, SEQ_LEN)
    print(f"✅ Prepared sequences: X={X.shape}, y={y.shape}")

    # ✅ Load trained model
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"❌ Trained model not found at {MODEL_PATH}")
    model = load_model(MODEL_PATH)
    print(f"✅ Loaded trained model from {MODEL_PATH}")

    # ✅ Evaluate
    loss, acc = model.evaluate(X, y, verbose=1)
    print(f"\n📊 Model Evaluation Results:")
    print(f"   Loss: {loss:.4f}")
    print(f"   Accuracy: {acc:.4f}")

    # ✅ Predictions & Metrics
    y_pred = (model.predict(X) > 0.5).astype(int)

    print("\n📊 Classification Report:")
    print(classification_report(y, y_pred, zero_division=0))

    print("\n📊 Confusion Matrix:")
    print(confusion_matrix(y, y_pred))

if __name__ == "__main__":
    main()
