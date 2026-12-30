"""Gemini Flash wrapper for personalized recommendation generation"""
import json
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
        recent_feedback: List[str] = None,
        learning_signals: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, List[str]]:
        """Generate structured tips per IELTS skill in Vietnamese.
        
        Returns:
            {"reading": [...], "listening": [...], "writing": [...], "speaking": [...], "overall": [...]}
        """
        if not self.model:
            return self._fallback_tips(weakest_skill, weak_areas)
        
        prompt = build_tips_prompt(
            skill_scores, weakest_skill, weak_areas,
            pattern, target_band, recent_feedback,
            learning_signals=learning_signals,
        )
        
        try:
            response = self.model.generate_content(prompt)
            text = response.text.strip()
            
            # Strip markdown code fences if present
            if text.startswith("```"):
                # Remove ```json\n...\n```
                lines = text.split("\n")
                lines = [l for l in lines if not l.strip().startswith("```")]
                text = "\n".join(lines)
            
            # Parse JSON response
            parsed = json.loads(text)
            
            # Validate structure
            result = {}
            for skill in ["reading", "listening", "writing", "speaking", "overall"]:
                tips = parsed.get(skill, [])
                if isinstance(tips, str):
                    tips = [tips]
                result[skill] = [t for t in tips if isinstance(t, str) and t.strip()]
            
            # Ensure at least something is returned
            if not any(result.values()):
                return self._fallback_tips(weakest_skill, weak_areas)
            
            return result
            
        except json.JSONDecodeError:
            logger.warning(f"Gemini returned non-JSON tips, attempting line parse: {text[:200]}")
            # Fallback: try to parse as plain text lines, assign all to weakest skill
            tips = []
            for line in text.split("\n"):
                line = line.strip()
                if line and (line[0].isdigit() or line.startswith("-") or line.startswith("•")):
                    clean = line.lstrip("0123456789.-•) ").strip()
                    if clean:
                        tips.append(clean)
            if tips:
                result = {"reading": [], "listening": [], "writing": [], "speaking": [], "overall": []}
                result[weakest_skill if weakest_skill in result else "overall"] = tips[:3]
                result["overall"] = tips[3:5] if len(tips) > 3 else ["Duy trì lịch học đều đặn mỗi ngày."]
                return result
            return self._fallback_tips(weakest_skill, weak_areas)
            
        except Exception as e:
            logger.error(f"Gemini tips generation error: {e}")
            return self._fallback_tips(weakest_skill, weak_areas)
    
    async def generate_learning_path_narrative(
        self,
        current_band: float,
        target_band: float,
        milestones: List[Dict],
        weakest_skill: str,
        estimated_weeks: int,
        learning_signals: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Generate learning path narrative in Vietnamese"""
        if not self.model:
            return self._fallback_narrative(current_band, target_band, estimated_weeks)
        
        prompt = build_learning_path_prompt(
            current_band, target_band, milestones,
            weakest_skill, estimated_weeks,
            learning_signals=learning_signals,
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
    
    def _fallback_tips(self, weakest_skill: str, weak_areas: List[str]) -> Dict[str, List[str]]:
        """Structured fallback tips by skill"""
        return {
            "reading": [
                "Đọc skimming trước — nắm ý chính mỗi đoạn trong 2-3 phút.",
                "Gạch chân keywords trong câu hỏi trước khi đọc passage."
            ],
            "listening": [
                "Nghe podcast/TED Talk mỗi ngày, bắt đầu từ chủ đề quen thuộc.",
                "Đọc câu hỏi trước khi audio bắt đầu — predict đáp án."
            ],
            "writing": [
                "Luyện viết Task 2 mỗi ngày, tập trung vào cấu trúc 4 đoạn.",
                "Tập paraphrase đề bài — không lặp lại từ ngữ trong đề."
            ],
            "speaking": [
                "Tập nói Part 2 với đồng hồ bấm giờ — phải nói đủ 2 phút.",
                "Thu âm và nghe lại để nhận ra lỗi phát âm."
            ],
            "overall": [
                "Dành ít nhất 60 phút mỗi ngày, chia đều cho kỹ năng yếu nhất và ôn luyện toàn diện."
            ]
        }
    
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
