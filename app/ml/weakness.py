"""Weakness Detector — K-Means clustering + skill analysis"""
import os
import numpy as np
import joblib
import logging
from typing import Dict, List, Any

from app.core.config import WEAKNESS_MODEL_PATH

logger = logging.getLogger(__name__)

_model = None

SKILL_NAMES = ["reading", "listening", "writing", "speaking"]


def load_model():
    """Load trained K-Means model from disk"""
    global _model
    if os.path.exists(WEAKNESS_MODEL_PATH):
        _model = joblib.load(WEAKNESS_MODEL_PATH)
        logger.info(f"Weakness detector model loaded from {WEAKNESS_MODEL_PATH}")
    else:
        logger.warning(f"No trained model found at {WEAKNESS_MODEL_PATH}. Using heuristic.")
        _model = None


def detect_weakness(skill_scores: Dict[str, float]) -> Dict[str, Any]:
    """
    Detect weakest skills and skill patterns.
    
    Returns:
        {
            weakest_skill: str,
            weak_areas: list[str],
            skill_gaps: dict,
            cluster: int,
            pattern: str
        }
    """
    if not skill_scores:
        return {
            "weakest_skill": "unknown",
            "weak_areas": [],
            "skill_gaps": {},
            "cluster": -1,
            "pattern": "insufficient_data"
        }
    
    # Calculate statistics
    scores = {s: skill_scores.get(s, 0.0) for s in SKILL_NAMES}
    available_scores = {s: v for s, v in scores.items() if v > 0}
    
    if not available_scores:
        extra_positive = {
            k: float(v)
            for k, v in skill_scores.items()
            if k not in SKILL_NAMES
            and isinstance(v, (int, float))
            and not isinstance(v, bool)
            and float(v) > 0
        }
        if not extra_positive:
            return {
                "weakest_skill": "unknown",
                "weak_areas": SKILL_NAMES,
                "skill_gaps": {},
                "cluster": -1,
                "pattern": "no_scores"
            }
        non_mixed = {k: v for k, v in extra_positive.items() if k.lower() != "mixed"}
        weakest_extra = min(non_mixed, key=non_mixed.get) if non_mixed else "unknown"
        return {
            "weakest_skill": weakest_extra,
            "weak_areas": SKILL_NAMES,
            "skill_gaps": {},
            "cluster": -1,
            "pattern": "insufficient_data"
        }
    
    avg = np.mean(list(available_scores.values()))
    
    # Find weakest skill
    weakest_skill = min(available_scores, key=available_scores.get)
    
    # Find all weak areas (below average by > 0.5)
    weak_areas = [s for s, v in available_scores.items() if v < avg - 0.3]
    if not weak_areas:
        weak_areas = [weakest_skill]
    
    # Calculate gaps from average
    skill_gaps = {s: round(avg - v, 1) for s, v in available_scores.items()}
    
    # Detect pattern
    pattern = _detect_pattern(available_scores)
    
    # K-Means clustering (if model available)
    cluster = -1
    if _model is not None:
        try:
            feature_vec = np.array([scores[s] if scores[s] > 0 else avg for s in SKILL_NAMES]).reshape(1, -1)
            cluster = int(_model.predict(feature_vec)[0])
        except Exception as e:
            logger.warning(f"Cluster prediction failed: {e}")
    
    return {
        "weakest_skill": weakest_skill,
        "weak_areas": weak_areas,
        "skill_gaps": skill_gaps,
        "cluster": cluster,
        "pattern": pattern
    }


def _detect_pattern(scores: Dict[str, float]) -> str:
    """Detect learning pattern from skill distribution"""
    values = list(scores.values())
    
    if len(values) < 2:
        return "insufficient_data"
    
    std = np.std(values)
    avg = np.mean(values)
    
    # Productive skills (writing, speaking) vs Receptive (reading, listening)
    productive = np.mean([scores.get("writing", 0), scores.get("speaking", 0)])
    receptive = np.mean([scores.get("reading", 0), scores.get("listening", 0)])
    
    if std < 0.3:
        return "balanced"  # Đều giữa các skill
    
    if productive > 0 and receptive > 0:
        if receptive - productive > 1.0:
            return "receptive_dominant"  # Nghe đọc mạnh, nói viết yếu
        elif productive - receptive > 1.0:
            return "productive_dominant"  # Nói viết mạnh, nghe đọc yếu
    
    if scores.get("writing", 0) < avg - 1.0:
        return "writing_gap"  # Writing yếu rõ rệt (phổ biến nhất)
    
    if scores.get("speaking", 0) < avg - 1.0:
        return "speaking_gap"
    
    return "moderate_imbalance"


# Auto-load
load_model()
