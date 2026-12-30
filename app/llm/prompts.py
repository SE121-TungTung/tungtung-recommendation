"""Prompt templates for Gemini Flash — structured by IELTS skill"""
from typing import Any, Dict, List, Optional


def format_learning_signals(learning_signals: Optional[Dict[str, Any]]) -> str:
    """Summarize the 6 learning signals concisely in Vietnamese for LLM prompts."""
    if not learning_signals or not isinstance(learning_signals, dict):
        return "Chưa có tín hiệu bổ sung"

    parts: List[str] = []
    cat = learning_signals.get("adaptive_quiz")
    if isinstance(cat, dict) and cat.get("estimated_band") is not None:
        theta_str = f", theta={cat['theta']}" if cat.get("theta") is not None else ""
        parts.append(f"CAT 3PL-IRT: Band {cat['estimated_band']}{theta_str}")

    fc = learning_signals.get("flashcards")
    if isinstance(fc, dict):
        due = fc.get("due_today", 0)
        parts.append(f"Flashcard FSRS: {due} thẻ đến hạn")

    pron = learning_signals.get("pronunciation")
    if isinstance(pron, dict) and (pron.get("average_score") is not None or pron.get("avg_score") is not None):
        score = pron.get("average_score") if pron.get("average_score") is not None else pron.get("avg_score")
        weak_p = pron.get("weak_phonemes") or []
        weak_txt = ""
        if isinstance(weak_p, list) and weak_p:
            names = [p.get("phoneme", "") for p in weak_p[:3] if isinstance(p, dict) and p.get("phoneme")]
            if names:
                weak_txt = f" (âm yếu: {', '.join(names)})"
        parts.append(f"Phát âm AI: {score}/100{weak_txt}")

    mis = learning_signals.get("mistakes")
    if isinstance(mis, dict):
        cnt = mis.get("unresolved_count", 0)
        top = mis.get("top_skill")
        top_txt = f", nhiều nhất: {top}" if top else ""
        parts.append(f"Sổ tay lỗi sai: {cnt} câu chưa sửa{top_txt}")

    streak = learning_signals.get("streak")
    if isinstance(streak, dict) and streak.get("current_streak") is not None:
        parts.append(f"Chuỗi ngày học: {streak['current_streak']} ngày")

    att = learning_signals.get("attendance")
    if isinstance(att, dict) and att.get("attendance_rate") is not None:
        parts.append(f"Chuyên cần lớp: {att['attendance_rate']}%")

    suggested_tests = learning_signals.get("suggested_tests")
    if isinstance(suggested_tests, list) and suggested_tests:
        titles = [t.get("title", "") for t in suggested_tests[:2] if isinstance(t, dict) and t.get("title")]
        if titles:
            parts.append(f"Đề gợi ý phù hợp: {', '.join(titles)}")

    return "; ".join(parts) if parts else "Chưa có tín hiệu bổ sung"


def build_tips_prompt(
    skill_scores: Dict[str, float],
    weakest_skill: str,
    weak_areas: List[str],
    pattern: str,
    target_band: float,
    recent_feedback: List[str] = None,
    learning_signals: Optional[Dict[str, Any]] = None,
) -> str:
    scores_str = ", ".join(f"{k}: {v}" for k, v in skill_scores.items()) or "Chưa có dữ liệu"
    weak_str = ", ".join(weak_areas) or "Chưa xác định"
    feedback_str = "\n".join(recent_feedback[:5]) if recent_feedback else "Không có"
    signals_str = format_learning_signals(learning_signals)
    
    return f"""Bạn là chuyên gia IELTS với 15 năm kinh nghiệm. Hãy cho lời khuyên CỤ THỂ và THỰC TẾ bằng tiếng Việt, CHIA THEO TỪNG KỸ NĂNG.

Thông tin học viên:
- Điểm hiện tại: {scores_str}
- Kỹ năng yếu nhất: {weakest_skill}
- Các kỹ năng cần cải thiện: {weak_str}
- Pattern học tập: {pattern}
- Mục tiêu band: {target_band}
- 6 tín hiệu học tập tổng hợp: {signals_str}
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
    estimated_weeks: int,
    learning_signals: Optional[Dict[str, Any]] = None,
) -> str:
    milestones_str = "\n".join(
        f"- Tháng {m.get('month', '?')}: Band {m.get('target_band', '?')} ({m.get('target_cefr', '?')}) — Focus: {m.get('focus', '?')}"
        for m in milestones
    )
    signals_str = format_learning_signals(learning_signals)
    
    return f"""Bạn là tư vấn viên học thuật IELTS. Hãy viết một đoạn mô tả lộ trình học tập bằng tiếng Việt (3-5 câu).

Thông tin:
- Band hiện tại: {current_band}
- Mục tiêu: {target_band}
- Thời gian ước tính: {estimated_weeks} tuần
- Kỹ năng yếu nhất: {weakest_skill}
- 6 tín hiệu học tập tổng hợp: {signals_str}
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
