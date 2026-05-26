"""Train K-Means Weakness Detector + Time-to-Target Estimator"""
import os
import pandas as pd
import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

try:
    from xgboost import XGBRegressor
except ImportError:
    from sklearn.ensemble import GradientBoostingRegressor as XGBRegressor

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error


SKILL_COLS = ["reading", "listening", "writing", "speaking"]
FEATURE_COLS = [
    "reading", "listening", "writing", "speaking",
    "attendance_rate", "days_enrolled",
    "target_band", "score_velocity",
    "exam_type_ielts", "exam_type_cefr"
]


def train_weakness():
    """Train K-Means clustering for student skill profiles"""
    model_dir = os.path.join(os.path.dirname(__file__), "..", "models")
    data_path = os.path.join(model_dir, "synthetic_data.csv")
    
    if not os.path.exists(data_path):
        print("No training data. Run: python -m training.generate_synthetic_data")
        return
    
    df = pd.read_csv(data_path)
    X = df[SKILL_COLS]
    
    # Find optimal k
    best_k, best_score = 5, -1
    for k in range(3, 8):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)
        score = silhouette_score(X, labels)
        print(f"  K={k}: silhouette={score:.3f}")
        if score > best_score:
            best_k, best_score = k, score
    
    print(f"\nBest K={best_k} (silhouette={best_score:.3f})")
    
    model = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    model.fit(X)
    
    # Print cluster centers
    print("\nCluster Centers:")
    for i, center in enumerate(model.cluster_centers_):
        print(f"  Cluster {i}: R={center[0]:.1f} L={center[1]:.1f} W={center[2]:.1f} S={center[3]:.1f}")
    
    output_path = os.path.join(model_dir, "weakness_detector.joblib")
    joblib.dump(model, output_path)
    print(f"Saved -> {output_path}")


def train_time_estimator():
    """Train Gradient Boosting for time-to-target estimation"""
    model_dir = os.path.join(os.path.dirname(__file__), "..", "models")
    data_path = os.path.join(model_dir, "synthetic_data.csv")
    
    if not os.path.exists(data_path):
        print("No training data.")
        return
    
    df = pd.read_csv(data_path)
    X = df[FEATURE_COLS]
    y = df["weeks_to_target"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = XGBRegressor(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.1,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    
    print(f"\n{'='*40}")
    print(f"Time Estimator Results:")
    print(f"  MAE: {mae:.1f} weeks")
    print(f"{'='*40}")
    
    output_path = os.path.join(model_dir, "time_estimator.joblib")
    joblib.dump(model, output_path)
    print(f"Saved -> {output_path}")


if __name__ == "__main__":
    print("Training Weakness Detector (K-Means)...")
    print("=" * 40)
    train_weakness()
    
    print("\n\nTraining Time-to-Target Estimator...")
    print("=" * 40)
    train_time_estimator()
