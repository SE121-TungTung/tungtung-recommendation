"""Prompt templates for Gemini Flash — structured by IELTS skill"""
from typing import Dict, List


def build_tips_prompt(
    skill_scores: Dict[str, float],
    weakest_skill: str,
    weak_areas: List[str],
    pattern: str,
    target_band: float,
    recent_feedback: List[str] = None
) -> str:
    scores_str = ", ".join(f"{k}: {v}" for k, v in skill_scores.items()) or "Chưa có dữ liệu"
    weak_str = ", ".join(weak_areas) or "Chưa xác định"
    feedback_str = "\n".join(recent_feedback[:5]) if recent_feedback else "Không có"
    
    return f"""Bạn là chuyên gia IELTS với 15 năm kinh nghiệm. Hãy cho lời khuyên CỤ THỂ và THỰC TẾ bằng tiếng Việt, CHIA THEO TỪNG KỸ NĂNG.

Thông tin học viên:
- Điểm hiện tại: {scores_str}
- Kỹ năng yếu nhất: {weakest_skill}
- Các kỹ năng cần cải thiện: {weak_str}
- Pattern học tập: {pattern}
- Mục tiêu band: {target_band}
- Feedback AI gần đây từ các bài thi: {feedback_str}

YÊU CẦU TRẢ LỜI ĐÚNG ĐỊNH DẠNG JSON sau (không thêm text ngoài JSON):
{{
  "reading": ["tip cụ thể cho Reading"],
  "listening": ["tip cụ thể cho Listening"],
  "writing": ["tip cụ thể cho Writing"],
  "speaking": ["tip cụ thể cho Speaking"],
  "overall": ["tip tổng hợp chiến lược chung"]
}}

QUY TẮC:
1. Mỗi skill cho 1-2 tips cụ thể, actionable. VD: "Luyện skimming 1 bài mỗi ngày, đặt timer 15 phút" — KHÔNG viết chung chung "luyện reading".
2. Kỹ năng yếu nhất ({weakest_skill}) cho 2 tips, các kỹ năng khác cho 1 tip.
3. "overall" cho 1 tip chiến lược tổng hợp (quản lý thời gian, lịch học, mental...).
4. Nếu có feedback AI → dựa trên feedback đó để cho tips phù hợp.
5. Phù hợp với trình độ hiện tại — không cho tip quá nâng cao nếu band thấp.
6. Dùng tiếng Việt tự nhiên, dễ hiểu.
7. CHỈ trả lời JSON, không thêm markdown hay text."""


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
