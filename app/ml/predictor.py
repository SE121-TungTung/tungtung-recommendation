"""Score Predictor — XGBoost regression for IELTS band prediction"""
import os
import numpy as np
import joblib
import logging
from typing import Dict, Any

from app.core.config import PREDICTOR_MODEL_PATH
from app.ml.feature_engineering import CANONICAL_SKILLS, extract_features

logger = logging.getLogger(__name__)

# Global model instance
_model = None


def load_model():
    """Load trained XGBoost model from disk"""
    global _model
    if os.path.exists(PREDICTOR_MODEL_PATH):
        _model = joblib.load(PREDICTOR_MODEL_PATH)
        logger.info(f"Score predictor model loaded from {PREDICTOR_MODEL_PATH}")
    else:
        logger.warning(f"No trained model found at {PREDICTOR_MODEL_PATH}. Using heuristic fallback.")
        _model = None


def predict_score(
    skill_scores: Dict[str, float],
    attendance_rate: float,
    days_enrolled: int,
    target_band: float,
    score_history: list = None,
    exam_type: str = "ielts"
) -> Dict[str, Any]:
    """
    Predict future band score.
    
    Returns:
        {predicted_band, confidence}
    """
    global _model

    scores = skill_scores or {}
    positive_vals = [
        float(v)
        for v in scores.values()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) > 0
    ]
    if not positive_vals:
        return {"predicted_band": 0.0, "confidence": 0.0}

    if _model is not None:
        # ML prediction
        features = extract_features(
            scores, attendance_rate, days_enrolled,
            target_band, score_history, exam_type
        )
        predicted = float(_model.predict(features)[0])
        predicted = round(max(0.0, min(9.0, predicted)) * 2) / 2  # Round to nearest 0.5

        current_avg = float(np.mean(positive_vals))
        min_plausible = round(max(0.0, current_avg - 0.5) * 2) / 2
        if predicted < min_plausible:
            logger.warning(
                "XGBoost predicted implausibly low band %.1f vs current avg %.2f; clamping to half-band avg.",
                predicted,
                current_avg,
            )
            predicted = round(min(9.0, current_avg) * 2) / 2

        canonical_count = sum(
            1
            for s in CANONICAL_SKILLS
            if isinstance(scores.get(s), (int, float))
            and not isinstance(scores.get(s), bool)
            and float(scores.get(s)) > 0
        )

        # Confidence from model (use predict_proba proxy or variance)
        confidence = 0.75  # Baseline for XGBoost
        if hasattr(_model, 'predict') and canonical_count >= 3:
            confidence = min(0.95, 0.6 + canonical_count * 0.05 + (attendance_rate / 100) * 0.15)
        
        return {"predicted_band": predicted, "confidence": round(confidence, 2)}
    
    # Heuristic fallback when no trained model available
    return _heuristic_predict(scores, attendance_rate, days_enrolled, target_band, score_history)


def _heuristic_predict(
    skill_scores: Dict[str, float],
    attendance_rate: float,
    days_enrolled: int,
    target_band: float,
    score_history: list = None
) -> Dict[str, Any]:
    """
    Rule-based prediction fallback.
    Logic from business_spec §13.2
    """
    if not skill_scores:
        return {"predicted_band": 0.0, "confidence": 0.0}
    
    current_avg = np.mean(list(skill_scores.values()))
    
    # Estimate improvement based on attendance and time
    months = days_enrolled / 30.0
    attendance_factor = max(attendance_rate / 100.0, 0.3)
    
    # Base improvement: ~0.15 band per month with 100% attendance
    improvement = 0.15 * months * attendance_factor
    
    # Velocity from history
    if score_history and len(score_history) >= 2:
        from app.ml.feature_engineering import _calculate_velocity
        velocity = _calculate_velocity(score_history)
        if velocity > 0:
            improvement = max(improvement, velocity * months)
    
    predicted = round((current_avg + improvement) * 2) / 2  # Round to 0.5
    predicted = max(0.0, min(9.0, predicted))
    
    confidence = 0.45  # Lower confidence for heuristic
    if len(skill_scores) >= 4 and months >= 1:
        confidence = 0.60
    
    return {"predicted_band": predicted, "confidence": round(confidence, 2)}


# Auto-load model on module import
load_model()
