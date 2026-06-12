from pydantic import BaseModel
from typing import Optional, List, Dict, Any


class MaterialSuggestion(BaseModel):
    title: str
    source: str = ""
    relevance_score: float = 0.0


class SkillTips(BaseModel):
    """Tips grouped by IELTS skill + overall strategy"""
    reading: List[str] = []
    listening: List[str] = []
    writing: List[str] = []
    speaking: List[str] = []
    overall: List[str] = []


class RecommendationData(BaseModel):
    title: str
    skill: str
    difficulty: str = "medium"
    suggested_test_ids: List[str] = []
    tips: SkillTips = SkillTips()
    materials: List[MaterialSuggestion] = []


class Milestone(BaseModel):
    month: int
    target_band: float
    target_cefr: str
    focus: str
    rationale: str = ""
    tasks: List[str] = []


class LearningPath(BaseModel):
    estimated_weeks: int
    milestones: List[Milestone] = []
    narrative: str = ""


class NudgeMessage(BaseModel):
    message: str
    days_inactive: int
    urgency: str = "low"  # low, medium, high


class RecommendationResponse(BaseModel):
    """Full recommendation response matching API contract"""
    predicted_band: float
    predicted_cefr: str
    weakest_skill: str
    estimated_weeks: int
    confidence: float = 0.0
    
    # Gap info
    current_band: float = 0.0
    current_cefr: str = ""
    target_band: float = 0.0
    target_cefr: str = ""
    gap_description: str = ""
    
    recommendation_type: str  # daily_practice | mock_exam | nudge
    recommendation_data: RecommendationData
    learning_path: LearningPath
    nudge: Optional[NudgeMessage] = None
