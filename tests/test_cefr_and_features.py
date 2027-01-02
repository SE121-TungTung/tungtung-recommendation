"""Unit tests for CEFR mapping, feature engineering, config, and security."""
from app.core.cefr_mapping import (
    band_to_cefr,
    cefr_to_band,
    get_gap_description,
    normalize_target,
)
from app.core.security import verify_api_key
from app.ml.feature_engineering import _calculate_velocity, extract_features, get_feature_names
import pytest
from fastapi import HTTPException
from unittest.mock import patch


def test_band_to_cefr_and_back():
    assert band_to_cefr(0.5) == "A1"
    assert band_to_cefr(1.5) == "A1"
    assert band_to_cefr(3.0) == "A2"
    assert band_to_cefr(4.5) == "B1"
    assert band_to_cefr(6.0) == "B2"
    assert band_to_cefr(7.5) == "C1"
    assert band_to_cefr(8.5) == "C2"
    assert band_to_cefr(9.5) == "C2"

    assert cefr_to_band("b2") == 6.0
    assert cefr_to_band("C1") == 7.5
    assert cefr_to_band("UNKNOWN") == 5.0


def test_normalize_target_and_gap_description():
    assert normalize_target(target_band=7.0) == 7.0
    assert normalize_target(target_cefr="B2") == 6.0
    assert normalize_target() == 6.0

    reached = get_gap_description(7.0, 6.5)
    assert "đạt mục tiêu" in reached

    gap_msg = get_gap_description(5.5, 7.0)
    assert "Khoảng cách: 1.5 band" in gap_msg


def test_feature_engineering_and_velocity():
    names = get_feature_names()
    assert len(names) == 10
    assert "score_velocity" in names

    assert _calculate_velocity([]) == 0.0
    assert _calculate_velocity([{"date": "2026-01-01", "score": 5.0}]) == 0.0
    assert _calculate_velocity([{"date": "2026-01-01", "score": 5.0}, {"date": "", "score": 6.0}]) == 0.0
    assert _calculate_velocity([{"date": "2026-01-01", "score": 5.0}, {"date": "2026-01-01", "score": 5.5}]) == 0.0

    hist = [
        {"date": "2026-01-01T10:00:00", "score": 5.0},
        {"date": "2026-01-31T10:00:00", "score": 6.0},
    ]
    vel = _calculate_velocity(hist)
    assert vel == 1.0

    vec = extract_features(
        {"reading": 6.0, "listening": 6.5, "writing": 5.5, "speaking": 5.5},
        attendance_rate=90.0,
        days_enrolled=60,
        target_band=7.0,
        score_history=hist,
        exam_type="ielts",
    )
    assert vec.shape == (1, 10)
    assert vec[0][8] == 1.0
    assert vec[0][9] == 0.0


def test_feature_engineering_imputes_missing_and_non_canonical_skills():
    vec_mixed = extract_features({"mixed": 6.5}, attendance_rate=0.0, days_enrolled=0, target_band=7.5)
    assert list(vec_mixed[0][:4]) == [6.5, 6.5, 6.5, 6.5]

    vec_grammar = extract_features({"grammar": 6.5}, attendance_rate=0.0, days_enrolled=0, target_band=7.5)
    assert list(vec_grammar[0][:4]) == [6.5, 6.5, 6.5, 6.5]

    vec_single = extract_features({"reading": 6.5}, attendance_rate=0.0, days_enrolled=0, target_band=7.5)
    assert list(vec_single[0][:4]) == [6.5, 6.5, 6.5, 6.5]

    vec_two = extract_features(
        {"reading": 6.0, "listening": 7.0}, attendance_rate=0.0, days_enrolled=0, target_band=7.5
    )
    assert list(vec_two[0][:4]) == [6.0, 7.0, 6.5, 6.5]

    vec_empty = extract_features({}, attendance_rate=0.0, days_enrolled=0, target_band=7.5)
    assert list(vec_empty[0][:4]) == [0.0, 0.0, 0.0, 0.0]

    vec_zero = extract_features({"reading": 0.0}, attendance_rate=0.0, days_enrolled=0, target_band=7.5)
    assert list(vec_zero[0][:4]) == [0.0, 0.0, 0.0, 0.0]


def test_verify_api_key():
    with patch("app.core.security.INTERNAL_API_KEY", "dev-key"):
        assert verify_api_key(None) is True

    with patch("app.core.security.INTERNAL_API_KEY", "secret-123"):
        assert verify_api_key("secret-123") is True
        with pytest.raises(HTTPException) as exc:
            verify_api_key("wrong")
        assert exc.value.status_code == 403
