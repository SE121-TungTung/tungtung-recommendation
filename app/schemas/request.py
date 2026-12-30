from pydantic import BaseModel, Field
from typing import Any, Optional, Dict, List


class RecommendationRequest(BaseModel):
    """Request from tungtung-be → tungtung-recommendation"""
    student_id: str
    skill_scores: Dict[str, float] = Field(
        default={},
        description="Average scores per skill: {reading: 5.5, listening: 6.0, ...}"
    )
    score_history: List[Dict] = Field(
        default=[],
        description="Historical scores: [{date, skill, score}, ...]"
    )
    attendance_rate: float = Field(default=0.0, ge=0, le=100)
    days_enrolled: int = Field(default=0, ge=0)
    target_band: Optional[float] = Field(None, ge=1.0, le=9.0)
    target_cefr: Optional[str] = Field(None, pattern=r"^(A1|A2|B1|B2|C1|C2)$")
    exam_type: str = Field(default="ielts", pattern=r"^(ielts|cefr)$")
    days_since_last_activity: int = Field(default=-1)
    recent_ai_feedback: List[str] = Field(default=[])
    suggested_test_ids: List[str] = Field(default=[], description="Pre-matched test IDs from backend")
    learning_signals: Optional[Dict[str, Any]] = Field(
        default=None,
        description="6 learning signals from tungtung-be (exam, pronunciation, flashcards, CAT, attendance/streak, mistakes)",
    )


class ScorePredictionRequest(BaseModel):
    """Lightweight request for score prediction only"""
    skill_scores: Dict[str, float]
    attendance_rate: float = 0.0
    days_enrolled: int = 0
    target_band: Optional[float] = None
    exam_type: str = "ielts"
