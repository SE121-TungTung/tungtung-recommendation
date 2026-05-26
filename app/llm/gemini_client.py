"""Gemini Flash wrapper for personalized recommendation generation"""
import logging
from typing import Dict, List, Any, Optional

import google.generativeai as genai
from app.core.config import GEMINI_API_KEY
from app.llm.prompts import (
    build_tips_prompt,
    build_learning_path_prompt,
    build_nudge_prompt,
)

logger = logging.getLogger(__name__)

# Configure Gemini
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)


class GeminiClient:
    def __init__(self):
        self.model = genai.GenerativeModel("gemini-2.0-flash") if GEMINI_API_KEY else None
    
    async def generate_tips(
        self,
        skill_scores: Dict[str, float],
        weakest_skill: str,
        weak_areas: List[str],
        pattern: str,
        target_band: float,
        recent_feedback: List[str] = None
    ) -> List[str]:
        """Generate 5 personalized tips in Vietnamese"""
        if not self.model:
            return self._fallback_tips(weakest_skill, weak_areas)
        
        prompt = build_tips_prompt(
            skill_scores, weakest_skill, weak_areas,
            pattern, target_band, recent_feedback
        )
        
        try:
            response = self.model.generate_content(prompt)
            text = response.text.strip()
            # Parse numbered tips
            tips = []
            for line in text.split("\n"):
                line = line.strip()
                if line and (line[0].isdigit() or line.startswith("-") or line.startswith("•")):
                    # Remove leading number/bullet
                    clean = line.lstrip("0123456789.-•) ").strip()
                    if clean:
                        tips.append(clean)
            return tips[:5] if tips else [text]
        except Exception as e:
            logger.error(f"Gemini tips generation error: {e}")
            return self._fallback_tips(weakest_skill, weak_areas)
    
    async def generate_learning_path_narrative(
        self,
        current_band: float,
        target_band: float,
        milestones: List[Dict],
        weakest_skill: str,
        estimated_weeks: int
    ) -> str:
        """Generate learning path narrative in Vietnamese"""
        if not self.model:
            return self._fallback_narrative(current_band, target_band, estimated_weeks)
        
        prompt = build_learning_path_prompt(
            current_band, target_band, milestones,
            weakest_skill, estimated_weeks
        )
        
        try:
            response = self.model.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            logger.error(f"Gemini learning path error: {e}")
            return self._fallback_narrative(current_band, target_band, estimated_weeks)
    
    async def generate_nudge(
        self,
        days_inactive: int,
        current_band: float,
        target_band: float,
        weakest_skill: str
    ) -> Optional[str]:
        """Generate motivational nudge message"""
        if days_inactive < 3:
            return None
        
        if not self.model:
            return self._fallback_nudge(days_inactive)
        
        prompt = build_nudge_prompt(
            days_inactive, current_band, target_band, weakest_skill
        )
        
        try:
            response = self.model.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            logger.error(f"Gemini nudge error: {e}")
            return self._fallback_nudge(days_inactive)
    
    # ─── Fallbacks ────────────────────────────────────────────────────
    
    def _fallback_tips(self, weakest_skill: str, weak_areas: List[str]) -> List[str]:
        tips_map = {
            "writing": [
                "Luyện viết Task 2 mỗi ngày với topic IELTS phổ biến, tập trung vào cấu trúc đoạn văn.",
                "Đọc các bài mẫu band 7+ và phân tích cách sử dụng linking words.",
                "Tập paraphrase đề bài — không lặp lại từ trong đề.",
                "Mở rộng vốn từ theo chủ đề: Education, Technology, Environment.",
                "Viết xong thì tự sửa: kiểm tra ngữ pháp, mạch lạc, từ vựng trước khi nộp."
            ],
            "speaking": [
                "Tập nói với đồng hồ bấm giờ — Part 2 phải nói đủ 2 phút.",
                "Thu âm và nghe lại để nhận ra lỗi phát âm, ngữ pháp.",
                "Học các cụm từ tự nhiên (collocations) thay vì từ đơn lẻ.",
                "Luyện paraphrasing câu hỏi trước khi trả lời.",
                "Tập kể chuyện có cấu trúc: mở đầu, phát triển, kết luận."
            ],
            "reading": [
                "Đọc skimming trước — nắm ý chính mỗi đoạn trong 2-3 phút.",
                "Luyện kỹ thuật scanning để tìm thông tin cụ thể nhanh hơn.",
                "Đọc bài báo tiếng Anh mỗi ngày (BBC, The Guardian) để quen cấu trúc.",
                "Gạch chân keywords trong câu hỏi trước khi đọc passage.",
                "Quản lý thời gian: max 20 phút per passage."
            ],
            "listening": [
                "Nghe podcast/TED Talk mỗi ngày — bắt đầu từ chủ đề quen thuộc.",
                "Luyện nghe và ghi chép (note-taking) — tập trung từ khóa.",
                "Đọc câu hỏi trước khi audio bắt đầu.",
                "Tập nghe accent khác nhau: British, Australian, American.",
                "Làm bài nghe trong điều kiện thực tế — không dừng lại."
            ]
        }
        return tips_map.get(weakest_skill, tips_map["writing"])
    
    def _fallback_narrative(self, current: float, target: float, weeks: int) -> str:
        months = max(1, weeks // 4)
        return (
            f"Với trình độ hiện tại band {current}, bạn cần khoảng {months} tháng "
            f"({weeks} tuần) để đạt mục tiêu band {target}. "
            f"Hãy duy trì lịch học đều đặn và tập trung vào kỹ năng yếu nhất."
        )
    
    def _fallback_nudge(self, days: int) -> str:
        if days >= 7:
            return f"⚠️ Bạn đã không học {days} ngày rồi! Hãy quay lại luyện tập ngay hôm nay để không mất đà tiến bộ."
        return f"Bạn đã nghỉ {days} ngày. Hãy dành ít nhất 30 phút hôm nay để luyện tập nhé! 💪"


# Global instance
gemini_client = GeminiClient()
