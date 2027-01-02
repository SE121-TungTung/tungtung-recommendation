"""Feature engineering for ML models"""
import numpy as np
from typing import Dict, List, Any


CANONICAL_SKILLS = ("reading", "listening", "writing", "speaking")


def extract_features(
    skill_scores: Dict[str, float],
    attendance_rate: float,
    days_enrolled: int,
    target_band: float,
    score_history: List[Dict[str, Any]] = None,
    exam_type: str = "ielts"
) -> np.ndarray:
    """
    Extract feature vector for ML models.
    
    Features (10 dimensions):
        0: reading score (0-9)
        1: listening score (0-9)
        2: writing score (0-9)
        3: speaking score (0-9)
        4: attendance_rate (0-100)
        5: days_enrolled
        6: target_band_normalized (0-9)
        7: score_velocity (band improvement per month)
        8: exam_type_ielts (one-hot)
        9: exam_type_cefr (one-hot)
    """
    scores = skill_scores or {}
    positive_vals = [
        float(v)
        for v in scores.values()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) > 0
    ]
    fallback_avg = float(np.mean(positive_vals)) if positive_vals else 0.0

    def _get_skill(skill: str) -> float:
        raw = scores.get(skill)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and float(raw) > 0:
            return float(raw)
        return fallback_avg

    reading = _get_skill("reading")
    listening = _get_skill("listening")
    writing = _get_skill("writing")
    speaking = _get_skill("speaking")
    
    # Calculate score velocity from history
    velocity = _calculate_velocity(score_history) if score_history else 0.0
    
    # One-hot encode exam type
    exam_ielts = 1.0 if exam_type == "ielts" else 0.0
    exam_cefr = 1.0 if exam_type == "cefr" else 0.0
    
    features = np.array([
        reading,
        listening,
        writing,
        speaking,
        attendance_rate,
        float(days_enrolled),
        float(target_band),
        velocity,
        exam_ielts,
        exam_cefr
    ])
    
    return features.reshape(1, -1)


def _calculate_velocity(score_history: List[Dict[str, Any]]) -> float:
    """
    Calculate score improvement velocity (band per month).
    Uses overall average score trend.
    """
    if not score_history or len(score_history) < 2:
        return 0.0
    
    from datetime import datetime
    
    # Group by date and calculate average
    date_scores = {}
    for entry in score_history:
        date_str = entry.get("date", "")
        score = entry.get("score", 0.0)
        if not date_str:
            continue
        
        # Truncate to date only
        date_key = date_str[:10]
        if date_key not in date_scores:
            date_scores[date_key] = []
        date_scores[date_key].append(score)
    
    if len(date_scores) < 2:
        return 0.0
    
    # Sort by date
    sorted_dates = sorted(date_scores.keys())
    first_date = datetime.fromisoformat(sorted_dates[0])
    last_date = datetime.fromisoformat(sorted_dates[-1])
    
    days_diff = (last_date - first_date).days
    if days_diff <= 0:
        return 0.0
    
    first_avg = np.mean(date_scores[sorted_dates[0]])
    last_avg = np.mean(date_scores[sorted_dates[-1]])
    
    # Band improvement per month (30 days)
    velocity = (last_avg - first_avg) / (days_diff / 30.0)
    
    return round(float(velocity), 4)


def get_feature_names() -> List[str]:
    """Return feature names for model interpretation"""
    return [
        "reading", "listening", "writing", "speaking",
        "attendance_rate", "days_enrolled",
        "target_band_normalized", "score_velocity",
        "exam_type_ielts", "exam_type_cefr"
    ]
