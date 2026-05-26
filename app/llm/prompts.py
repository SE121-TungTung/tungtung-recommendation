"""Prompt templates for Gemini Flash"""
from typing import Dict, List


def build_tips_prompt(
    skill_scores: Dict[str, float],
    weakest_skill: str,
    weak_areas: List[str],
    pattern: str,
    target_band: float,
    recent_feedback: List[str] = None
) -> str:
    scores_str = ", ".join(f"{k}: {v}" for k, v in skill_scores.items())
    weak_str = ", ".join(weak_areas)
    feedback_str = "\n".join(recent_feedback[:3]) if recent_feedback else "Không có"
    
    return f"""Bạn là chuyên gia IELTS với 15 năm kinh nghiệm. Hãy cho 5 tips cải thiện CỤ THỂ và THỰC TẾ bằng tiếng Việt.

Thông tin học viên:
- Điểm hiện tại: {scores_str}
- Kỹ năng yếu nhất: {weakest_skill}
- Các kỹ năng cần cải thiện: {weak_str}
- Pattern học tập: {pattern}
- Mục tiêu band: {target_band}
- Feedback AI gần đây: {feedback_str}

Yêu cầu:
1. Mỗi tip phải cụ thể, actionable (VD: "Viết 1 bài Task 2 mỗi ngày" chứ không phải "Luyện writing")
2. Ưu tiên kỹ năng yếu nhất ({weakest_skill})
3. Phù hợp với trình độ hiện tại
4. Nếu có feedback AI → cho tips dựa trên feedback đó
5. Dùng tiếng Việt tự nhiên, dễ hiểu

Trả lời đúng 5 tips, mỗi tip 1 dòng, đánh số 1-5."""


def build_learning_path_prompt(
    current_band: float,
    target_band: float,
    milestones: List[Dict],
    weakest_skill: str,
    estimated_weeks: int
) -> str:
    milestones_str = "\n".join(
        f"- Tháng {m.get('month', '?')}: Band {m.get('target_band', '?')} ({m.get('target_cefr', '?')}) — Focus: {m.get('focus', '?')}"
        for m in milestones
    )
    
    return f"""Bạn là tư vấn viên học thuật IELTS. Hãy viết một đoạn mô tả lộ trình học tập bằng tiếng Việt (3-5 câu).

Thông tin:
- Band hiện tại: {current_band}
- Mục tiêu: {target_band}
- Thời gian ước tính: {estimated_weeks} tuần
- Kỹ năng yếu nhất: {weakest_skill}
- Milestones:
{milestones_str}

Yêu cầu:
- Tóm tắt lộ trình một cách rõ ràng, động viên
- Nhấn mạnh focus chính mỗi giai đoạn
- Dùng tiếng Việt tự nhiên
- Không lặp lại thông tin milestones, mà tổng hợp thành narrative"""


def build_nudge_prompt(
    days_inactive: int,
    current_band: float,
    target_band: float,
    weakest_skill: str
) -> str:
    urgency = "cao" if days_inactive >= 7 else "trung bình"
    
    return f"""Bạn là AI coach cho trung tâm Anh ngữ. Viết 1 tin nhắn khích lệ ngắn gọn (1-2 câu) bằng tiếng Việt.

Thông tin:
- Học viên không hoạt động: {days_inactive} ngày
- Band hiện tại: {current_band}, mục tiêu: {target_band}
- Kỹ năng cần cải thiện: {weakest_skill}
- Mức độ cấp bách: {urgency}

Yêu cầu:
- Tone: Thân thiện, khích lệ nhưng không giáo điều
- Có emoji phù hợp
- Ngắn gọn (1-2 câu)
- Nhắc nhẹ về mục tiêu hoặc kỹ năng cần luyện"""
