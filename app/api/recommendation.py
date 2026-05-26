"""Main recommendation endpoint — the core API"""
import logging
import numpy as np
from fastapi import APIRouter

from app.schemas.request import RecommendationRequest
from app.schemas.response import (
    RecommendationResponse, RecommendationData, SkillTips,
    LearningPath, Milestone, NudgeMessage, MaterialSuggestion
)
from app.core.cefr_mapping import (
    band_to_cefr, normalize_target, get_gap_description
)
from app.ml.predictor import predict_score
from app.ml.weakness import detect_weakness
from app.ml.time_estimator import estimate_time_to_target
from app.llm.gemini_client import gemini_client

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/recommend", response_model=RecommendationResponse)
async def recommend(req: RecommendationRequest):
    """
    Generate full recommendation for a student.
    Called by tungtung-be proxy service.
    
    Pipeline:
        1. Handle empty data (onboarding students)
        2. ML: Score prediction (XGBoost)
        3. ML: Weakness detection (K-Means)
        4. ML: Time-to-target estimation
        5. LLM: Personalized tips per skill (Gemini Flash)
        6. LLM: Learning path narrative
        7. LLM: Nudge message (if inactive)
    """
    skill_scores = req.skill_scores
    target_band = normalize_target(req.target_band, req.target_cefr)
    
    # ── 0. Handle students with NO test data ─────────────────────────
    if not skill_scores:
        return _build_onboarding_response(req, target_band)
    
    # ── 1. Score Prediction ──────────────────────────────────────────
    prediction = predict_score(
        skill_scores=skill_scores,
        attendance_rate=req.attendance_rate,
        days_enrolled=req.days_enrolled,
        target_band=target_band,
        score_history=req.score_history,
        exam_type=req.exam_type
    )
    predicted_band = prediction["predicted_band"]
    predicted_cefr = band_to_cefr(predicted_band)
    confidence = prediction["confidence"]
    
    # Current average
    current_band = round(np.mean(list(skill_scores.values())), 1) if skill_scores else 0.0
    current_cefr = band_to_cefr(current_band)
    target_cefr = req.target_cefr or band_to_cefr(target_band)
    
    # ── 2. Weakness Detection ────────────────────────────────────────
    weakness = detect_weakness(skill_scores)
    weakest_skill = weakness["weakest_skill"]
    weak_areas = weakness["weak_areas"]
    pattern = weakness["pattern"]
    
    # ── 3. Time Estimation ───────────────────────────────────────────
    time_est = estimate_time_to_target(
        skill_scores=skill_scores,
        attendance_rate=req.attendance_rate,
        days_enrolled=req.days_enrolled,
        target_band=target_band,
        score_history=req.score_history,
        exam_type=req.exam_type
    )
    estimated_weeks = time_est["estimated_weeks"]
    
    # ── 4. Determine Recommendation Type ─────────────────────────────
    if req.days_since_last_activity >= 3:
        rec_type = "nudge"
    elif all(s >= target_band for s in skill_scores.values()) and skill_scores:
        rec_type = "mock_exam"
    else:
        rec_type = "daily_practice"
    
    # ── 5. LLM: Generate Structured Tips ─────────────────────────────
    tips_dict = await gemini_client.generate_tips(
        skill_scores=skill_scores,
        weakest_skill=weakest_skill,
        weak_areas=weak_areas,
        pattern=pattern,
        target_band=target_band,
        recent_feedback=req.recent_ai_feedback
    )
    
    # ── 6. Build Learning Path ───────────────────────────────────────
    milestones = _build_milestones(current_band, target_band, estimated_weeks)
    
    # LLM: Generate narrative
    narrative = await gemini_client.generate_learning_path_narrative(
        current_band=current_band,
        target_band=target_band,
        milestones=[m.model_dump() for m in milestones],
        weakest_skill=weakest_skill,
        estimated_weeks=estimated_weeks
    )
    
    # ── 7. Nudge (if inactive) ───────────────────────────────────────
    nudge = None
    if req.days_since_last_activity >= 3:
        nudge_text = await gemini_client.generate_nudge(
            days_inactive=req.days_since_last_activity,
            current_band=current_band,
            target_band=target_band,
            weakest_skill=weakest_skill
        )
        if nudge_text:
            urgency = "high" if req.days_since_last_activity >= 7 else "medium"
            nudge = NudgeMessage(
                message=nudge_text,
                days_inactive=req.days_since_last_activity,
                urgency=urgency
            )
    
    # ── 8. Build Title ───────────────────────────────────────────────
    title_map = {
        "daily_practice": f"Luyện {_skill_vn(weakest_skill)} — Band {round(current_band + 0.5, 1)}",
        "mock_exam": "Full Mock Exam — Bạn đã sẵn sàng!",
        "nudge": "Quay lại luyện tập nào! 💪"
    }
    
    # ── 9. Build difficulty ──────────────────────────────────────────
    weakest_score = skill_scores.get(weakest_skill, current_band)
    if weakest_score < 4.0:
        difficulty = "easy"
    elif weakest_score < 6.0:
        difficulty = "medium"
    else:
        difficulty = "hard"
    
    gap_desc = get_gap_description(current_band, target_band, target_cefr)
    
    return RecommendationResponse(
        predicted_band=predicted_band,
        predicted_cefr=predicted_cefr,
        weakest_skill=weakest_skill,
        estimated_weeks=estimated_weeks,
        confidence=confidence,
        current_band=current_band,
        current_cefr=current_cefr,
        target_band=target_band,
        target_cefr=target_cefr,
        gap_description=gap_desc,
        recommendation_type=rec_type,
        recommendation_data=RecommendationData(
            title=title_map.get(rec_type, "Gợi ý hôm nay"),
            skill=weakest_skill,
            difficulty=difficulty,
            suggested_test_ids=req.suggested_test_ids if hasattr(req, 'suggested_test_ids') else [],
            tips=SkillTips(**tips_dict),
            materials=[]
        ),
        learning_path=LearningPath(
            estimated_weeks=estimated_weeks,
            milestones=milestones,
            narrative=narrative
        ),
        nudge=nudge
    )


def _build_onboarding_response(req: RecommendationRequest, target_band: float) -> RecommendationResponse:
    """
    Special response for students with NO test history.
    Instead of generating nonsensical predictions, return an onboarding guide.
    """
    target_cefr = req.target_cefr or band_to_cefr(target_band)
    
    return RecommendationResponse(
        predicted_band=0.0,
        predicted_cefr="N/A",
        weakest_skill="unknown",
        estimated_weeks=0,
        confidence=0.0,
        current_band=0.0,
        current_cefr="N/A",
        target_band=target_band,
        target_cefr=target_cefr,
        gap_description="Chưa có đủ dữ liệu để phân tích. Hãy hoàn thành bài kiểm tra đầu tiên!",
        recommendation_type="onboarding",
        recommendation_data=RecommendationData(
            title="Bắt đầu hành trình IELTS của bạn! 🚀",
            skill="unknown",
            difficulty="easy",
            suggested_test_ids=req.suggested_test_ids if hasattr(req, 'suggested_test_ids') else [],
            tips=SkillTips(
                reading=[
                    "Bắt đầu đọc 1 bài báo tiếng Anh ngắn mỗi ngày (BBC Learning English).",
                    "Luyện kỹ năng skimming: đọc lướt bài trong 2 phút để nắm ý chính."
                ],
                listening=[
                    "Nghe podcast 6 Minute English (BBC) mỗi ngày — ngắn gọn, dễ hiểu.",
                    "Xem video TED-Ed có phụ đề tiếng Anh, tập nghe không nhìn sub."
                ],
                writing=[
                    "Viết nhật ký tiếng Anh 5-10 câu mỗi ngày để tạo thói quen.",
                    "Đọc 1 bài mẫu IELTS Writing Task 2 và phân tích cấu trúc bài."
                ],
                speaking=[
                    "Tập tự giới thiệu bản thân bằng tiếng Anh trong 1 phút.",
                    "Thu âm giọng nói mỗi ngày và so sánh với native speakers."
                ],
                overall=[
                    "Hoàn thành bài kiểm tra đầu tiên trên hệ thống để AI phân tích trình độ và đưa lộ trình chi tiết hơn!"
                ]
            ),
            materials=[]
        ),
        learning_path=LearningPath(
            estimated_weeks=0,
            milestones=[],
            narrative=(
                f"Chào mừng bạn đến với hành trình chinh phục IELTS! "
                f"Mục tiêu của bạn là band {target_band} ({target_cefr}). "
                f"Hãy bắt đầu bằng cách hoàn thành bài kiểm tra đầu tiên — "
                f"AI sẽ phân tích điểm mạnh/yếu và tạo lộ trình cá nhân hóa cho bạn."
            )
        ),
        nudge=None
    )


def _build_milestones(current_band: float, target_band: float, estimated_weeks: int) -> list:
    """Build monthly milestones from current to target"""
    months = max(1, estimated_weeks // 4)
    milestones = []
    
    gap = target_band - current_band
    if gap <= 0:
        return [Milestone(
            month=1,
            target_band=target_band,
            target_cefr=band_to_cefr(target_band),
            focus="Duy trì và ôn luyện toàn diện"
        )]
    
    # Focus areas by phase
    focus_phases = [
        "Grammar + Vocabulary cơ bản",
        "Reading + Listening tăng tốc",
        "Writing Task 1 & 2 chuyên sâu",
        "Speaking + Mock Exam tổng hợp",
        "Ôn tập toàn diện + Thi thử"
    ]
    
    for i in range(min(months, 5)):
        progress = (i + 1) / months
        milestone_band = round((current_band + gap * progress) * 2) / 2
        milestone_band = min(milestone_band, target_band)
        
        milestones.append(Milestone(
            month=i + 1,
            target_band=milestone_band,
            target_cefr=band_to_cefr(milestone_band),
            focus=focus_phases[min(i, len(focus_phases) - 1)]
        ))
    
    return milestones


def _skill_vn(skill: str) -> str:
    """Convert skill name to Vietnamese"""
    mapping = {
        "reading": "Đọc",
        "listening": "Nghe",
        "writing": "Viết",
        "speaking": "Nói"
    }
    return mapping.get(skill, skill.capitalize())
