"""Time-to-Target Estimator"""
import os
import numpy as np
import joblib
import logging
from typing import Dict, Any

from app.core.config import TIME_ESTIMATOR_MODEL_PATH
from app.ml.feature_engineering import extract_features

logger = logging.getLogger(__name__)

_model = None


def load_model():
    global _model
    if os.path.exists(TIME_ESTIMATOR_MODEL_PATH):
        _model = joblib.load(TIME_ESTIMATOR_MODEL_PATH)
        logger.info(f"Time estimator model loaded from {TIME_ESTIMATOR_MODEL_PATH}")
    else:
        _model = None


def estimate_time_to_target(
    skill_scores: Dict[str, float],
    attendance_rate: float,
    days_enrolled: int,
    target_band: float,
    score_history: list = None,
    exam_type: str = "ielts"
) -> Dict[str, Any]:
    """
    Estimate weeks remaining to reach target band.
    
    Returns:
        {estimated_weeks, confidence}
    """
    if not skill_scores:
        return {"estimated_weeks": 0, "confidence": 0.0}
    
    current_avg = np.mean(list(skill_scores.values()))
    gap = target_band - current_avg
    
    if gap <= 0:
        return {"estimated_weeks": 0, "confidence": 0.9}
    
    global _model
    
    if _model is not None:
        try:
            features = extract_features(
                skill_scores, attendance_rate, days_enrolled,
                target_band, score_history, exam_type
            )
            weeks = float(_model.predict(features)[0])
            weeks = max(1, round(weeks))
            return {"estimated_weeks": weeks, "confidence": 0.7}
        except Exception as e:
            logger.warning(f"Time estimator prediction failed: {e}")
    
    # Heuristic fallback (from business_spec §13.2)
    # WEEKS_PER_BAND_INCREMENT ≈ 8 weeks per 0.5 band
    weeks_per_half_band = 8
    base_weeks = (gap / 0.5) * weeks_per_half_band
    
    # Adjust for attendance
    attendance_factor = max(attendance_rate / 100.0, 0.3)
    adjusted_weeks = base_weeks / attendance_factor
    
    # Adjust for velocity if available
    if score_history and len(score_history) >= 2:
        from app.ml.feature_engineering import _calculate_velocity
        velocity = _calculate_velocity(score_history)
        if velocity > 0:
            months_needed = gap / velocity
            velocity_weeks = months_needed * 4.33
            adjusted_weeks = min(adjusted_weeks, velocity_weeks)
    
    estimated_weeks = max(1, round(adjusted_weeks))
    
    return {
        "estimated_weeks": estimated_weeks,
        "confidence": 0.45
    }


# Auto-load
load_model()
