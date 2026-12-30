"""Unit tests for FastAPI routes, prompts, and GeminiClient (mocked LLM)."""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.llm.gemini_client import GeminiClient
from app.llm.prompts import (
    build_learning_path_prompt,
    build_nudge_prompt,
    build_tips_prompt,
)
from app.main import app


client = TestClient(app)


def test_root_and_health():
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert r_root.json()["service"] == "tungtung-recommendation"

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "healthy"


def test_prompts_builders():
    signals = {
        "adaptive_quiz": {"estimated_band": 5.5, "theta": -0.2},
        "flashcards": {"due_today": 6},
        "pronunciation": {"average_score": 78, "weak_phonemes": [{"phoneme": "/θ/"}]},
        "mistakes": {"unresolved_count": 4, "top_skill": "reading"},
        "streak": {"current_streak": 7},
        "attendance": {"attendance_rate": 92},
    }
    p_tips = build_tips_prompt(
        {"reading": 6.0, "writing": 5.0}, "writing", ["writing"], "writing_gap", 7.0, ["Work on CC"], learning_signals=signals
    )
    assert "writing" in p_tips and "7.0" in p_tips
    assert "CAT 3PL-IRT: Band 5.5" in p_tips
    assert "6 thẻ đến hạn" in p_tips
    assert "4 câu chưa sửa" in p_tips
    p_path = build_learning_path_prompt(
        5.5, 7.0, [{"month": 1, "target_band": 6.0, "focus": "Grammar"}], "writing", 16, learning_signals=signals
    )
    assert "5.5" in p_path and "16" in p_path
    assert "Phát âm AI: 78/100" in p_path
    p_nudge = build_nudge_prompt(5, 5.5, 7.0, "speaking")
    assert "5" in p_nudge and "speaking" in p_nudge


@pytest.mark.anyio
async def test_gemini_client_fallbacks_and_parsing():
    gc = GeminiClient()

    # No model -> fallbacks
    gc.model = None
    tips_fb = await gc.generate_tips({"reading": 6.0}, "reading", ["reading"], "balanced", 7.0)
    assert len(tips_fb["reading"]) > 0
    assert "band 5.5" in await gc.generate_learning_path_narrative(5.5, 7.0, [], "reading", 12)
    assert await gc.generate_nudge(1, 5.5, 7.0, "reading") is None
    assert "3 ngày" in await gc.generate_nudge(3, 5.5, 7.0, "reading")
    assert "7 ngày" in await gc.generate_nudge(7, 5.5, 7.0, "reading")

    # Valid fenced JSON response
    fake_json = json.dumps({
        "reading": ["Read daily"],
        "listening": "Listen podcasts",
        "writing": ["Write essays"],
        "speaking": ["Speak out loud"],
        "overall": ["Stay consistent"],
    })
    gc.model = MagicMock()
    gc.model.generate_content.return_value = SimpleNamespace(text=f"```json\n{fake_json}\n```")
    parsed = await gc.generate_tips({"reading": 6.0}, "reading", ["reading"], "balanced", 7.0)
    assert parsed["reading"] == ["Read daily"]
    assert parsed["listening"] == ["Listen podcasts"]

    # Non-JSON bullet text fallback parser
    gc.model.generate_content.return_value = SimpleNamespace(text="- Tip one\n- Tip two\n- Tip three\n- Tip four")
    parsed_txt = await gc.generate_tips({"writing": 5.0}, "writing", ["writing"], "writing_gap", 7.0)
    assert len(parsed_txt["writing"]) == 3

    # Exception falls back cleanly
    gc.model.generate_content.side_effect = RuntimeError("quota")
    assert len((await gc.generate_tips({"writing": 5.0}, "writing", ["writing"], "writing_gap", 7.0))["overall"]) > 0
    assert "band 5.5" in await gc.generate_learning_path_narrative(5.5, 7.0, [], "writing", 8)
    assert "5 ngày" in await gc.generate_nudge(5, 5.5, 7.0, "writing")


def test_recommend_onboarding_and_full_pipeline():
    # Onboarding (empty skill_scores)
    r_onboard = client.post("/recommend", json={"student_id": "s1", "skill_scores": {}, "target_band": 6.5})
    assert r_onboard.status_code == 200
    assert r_onboard.json()["recommendation_type"] == "onboarding"

    # Full pipeline with daily_practice + mocked Gemini
    with (
        patch("app.api.recommendation.gemini_client.generate_tips", return_value={
            "reading": ["Tip R"], "listening": ["Tip L"], "writing": ["Tip W"], "speaking": ["Tip S"], "overall": ["Tip O"]
        }),
        patch("app.api.recommendation.gemini_client.generate_learning_path_narrative", return_value="Roadmap narrative"),
        patch("app.api.recommendation.gemini_client.generate_nudge", return_value="Come back!"),
    ):
        r_full = client.post("/recommend", json={
            "student_id": "s2",
            "skill_scores": {"reading": 5.5, "listening": 6.0, "writing": 4.5, "speaking": 5.0},
            "attendance_rate": 85.0,
            "days_enrolled": 45,
            "target_band": 7.0,
            "days_since_last_activity": 4,
            "score_history": [{"date": "2026-01-01", "score": 4.5}, {"date": "2026-02-01", "score": 5.0}],
        })
        assert r_full.status_code == 200
        body = r_full.json()
        assert body["recommendation_type"] == "nudge"
        assert body["nudge"] is not None
        assert len(body["learning_path"]["milestones"]) >= 1

        # Already reached target -> mock_exam
        r_mock = client.post("/recommend", json={
            "student_id": "s3",
            "skill_scores": {"reading": 7.5, "listening": 7.5, "writing": 7.0, "speaking": 7.0},
            "attendance_rate": 95.0,
            "days_enrolled": 90,
            "target_band": 7.0,
            "days_since_last_activity": 0,
        })
        assert r_mock.status_code == 200
        assert r_mock.json()["recommendation_type"] == "mock_exam"
