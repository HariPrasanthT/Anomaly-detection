# utils.py
import os
import pandas as pd
import numpy as np
import logging
from datetime import datetime

# =====================================================
# Logger Setup
# =====================================================
def setup_logger(name: str, log_file: str = None, level=logging.INFO):
    """
    Create and configure a logger.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File handler if path is provided
    if log_file:
        fh = logging.FileHandler(log_file)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger

# =====================================================
# File Handling
# =====================================================
def ensure_dir(path: str):
    """Make sure a directory exists."""
    os.makedirs(path, exist_ok=True)

def save_results(df: pd.DataFrame, output_dir: str, filename: str):
    """Save results safely to CSV."""
    ensure_dir(output_dir)
    file_path = os.path.join(output_dir, filename)
    df.to_csv(file_path, index=False)
    return file_path

# =====================================================
# Data Processing
# =====================================================
def read_data_in_chunks(file_path: str, chunk_size: int = 100000):
    """
    Generator to read large CSV in chunks.
    """
    for chunk in pd.read_csv(file_path, chunksize=chunk_size):
        yield chunk

def preprocess_data(df: pd.DataFrame):
    """
    Preprocess GPS dataset:
      - Remove unused columns
      - Handle missing values
      - Convert datatypes
    """
    cols_to_keep = ["latitude", "longitude", "altitude", "days_since", "date", "time"]
    df = df[[c for c in df.columns if c in cols_to_keep]].copy()

    # Drop NaN
    df = df.dropna()

    # Convert date + time into datetime
    if "date" in df.columns and "time" in df.columns:
        try:
            df["datetime"] = pd.to_datetime(df["date"].astype(str) + " " + df["time"].astype(str),
                                            errors="coerce")
            df = df.dropna(subset=["datetime"])
        except Exception:
            pass

    return df

# =====================================================
# Metrics
# =====================================================
def calculate_metrics(y_true, y_pred):
    """
    Simple anomaly detection metrics.
    """
    from sklearn.metrics import precision_score, recall_score, f1_score

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }

# =====================================================
# Alerts
# =====================================================
def generate_alert(message: str, severity: str = "INFO"):
    """
    Generate a simple alert message.
    """
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    alert_msg = f"[{severity}] {now} - {message}"
    print(alert_msg)
    return alert_msg
