"""Train XGBoost Score Predictor"""
import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

try:
    from xgboost import XGBRegressor
except ImportError:
    print("xgboost not installed. Run: pip install xgboost")
    exit(1)


FEATURE_COLS = [
    "reading", "listening", "writing", "speaking",
    "attendance_rate", "days_enrolled",
    "target_band", "score_velocity",
    "exam_type_ielts", "exam_type_cefr"
]
TARGET_COL = "predicted_band_3m"


def train():
    model_dir = os.path.join(os.path.dirname(__file__), "..", "models")
    data_path = os.path.join(model_dir, "synthetic_data.csv")
    
    if not os.path.exists(data_path):
        print("No training data found. Run: python -m training.generate_synthetic_data")
        return
    
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} records")
    
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    
    # Evaluate
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    print(f"\n{'='*40}")
    print(f"Score Predictor Results:")
    print(f"  MAE:  {mae:.3f} band")
    print(f"  RMSE: {rmse:.3f} band")
    print(f"{'='*40}")
    
    # Feature importance
    importance = dict(zip(FEATURE_COLS, model.feature_importances_))
    print("\nFeature Importance:")
    for feat, imp in sorted(importance.items(), key=lambda x: -x[1]):
        print(f"  {feat:25s} {imp:.4f}")
    
    # Save
    output_path = os.path.join(model_dir, "score_predictor.joblib")
    joblib.dump(model, output_path)
    print(f"\nModel saved -> {output_path}")


if __name__ == "__main__":
    train()
