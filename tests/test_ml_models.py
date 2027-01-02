"""Unit tests for ML predictor, time estimator, and weakness detector."""
from unittest.mock import MagicMock, patch
import numpy as np

from app.ml import predictor, time_estimator, weakness


def test_predictor_ml_and_heuristic():
    scores = {"reading": 6.0, "listening": 6.5, "writing": 5.5, "speaking": 5.5}
    hist = [{"date": "2026-01-01", "score": 5.0}, {"date": "2026-02-01", "score": 6.0}]

    # Heuristic empty & populated
    with patch.object(predictor, "_model", None):
        assert predictor.predict_score({}, 80.0, 30, 7.0) == {"predicted_band": 0.0, "confidence": 0.0}
        res_h = predictor.predict_score(scores, 90.0, 60, 7.0, hist)
        assert 0.0 <= res_h["predicted_band"] <= 9.0
        assert res_h["confidence"] == 0.6

    # ML model path
    fake_model = MagicMock()
    fake_model.predict.return_value = np.array([6.8])
    with patch.object(predictor, "_model", fake_model):
        res_ml = predictor.predict_score(scores, 90.0, 60, 7.5, hist)
        assert res_ml["predicted_band"] == 7.0
        assert res_ml["confidence"] >= 0.75

    # Missing model path leaves _model=None
    with patch("app.ml.predictor.os.path.exists", return_value=False):
        predictor.load_model()
        assert predictor._model is None


def test_time_estimator_ml_and_heuristic():
    scores = {"reading": 5.5, "listening": 6.0, "writing": 5.0, "speaking": 5.0}
    hist = [{"date": "2026-01-01", "score": 5.0}, {"date": "2026-02-01", "score": 5.5}]

    assert time_estimator.estimate_time_to_target({}, 90.0, 30, 7.0) == {"estimated_weeks": 0, "confidence": 0.0}
    assert time_estimator.estimate_time_to_target(scores, 90.0, 30, 5.0) == {"estimated_weeks": 0, "confidence": 0.9}

    with patch.object(time_estimator, "_model", None):
        res_h = time_estimator.estimate_time_to_target(scores, 80.0, 30, 7.0, hist)
        assert res_h["estimated_weeks"] >= 1
        assert res_h["confidence"] == 0.45

    fake_model = MagicMock()
    fake_model.predict.return_value = np.array([12.4])
    with patch.object(time_estimator, "_model", fake_model):
        res_ml = time_estimator.estimate_time_to_target(scores, 80.0, 30, 7.0)
        assert res_ml["estimated_weeks"] == 12
        assert res_ml["confidence"] == 0.7

    # Error inside model.predict falls back cleanly to heuristic
    bad_model = MagicMock()
    bad_model.predict.side_effect = RuntimeError("fail")
    with patch.object(time_estimator, "_model", bad_model):
        res_fb = time_estimator.estimate_time_to_target(scores, 80.0, 30, 7.0)
        assert res_fb["confidence"] == 0.45

    with patch("app.ml.time_estimator.os.path.exists", return_value=False):
        time_estimator.load_model()
        assert time_estimator._model is None


def test_weakness_detector_and_patterns():
    assert weakness.detect_weakness({})["pattern"] == "insufficient_data"
    assert weakness.detect_weakness({"reading": 0.0})["pattern"] == "no_scores"

    with patch.object(weakness, "_model", None):
        w_bal = weakness.detect_weakness({"reading": 6.0, "listening": 6.0, "writing": 6.0, "speaking": 6.0})
        assert w_bal["pattern"] == "balanced"
        assert w_bal["cluster"] == -1

        w_rec = weakness.detect_weakness({"reading": 7.5, "listening": 7.5, "writing": 5.0, "speaking": 5.5})
        assert w_rec["pattern"] == "receptive_dominant"
        assert w_rec["weakest_skill"] == "writing"

        w_prod = weakness.detect_weakness({"reading": 5.0, "listening": 5.0, "writing": 7.5, "speaking": 7.5})
        assert w_prod["pattern"] == "productive_dominant"

    fake_km = MagicMock()
    fake_km.predict.return_value = np.array([2])
    with patch.object(weakness, "_model", fake_km):
        w_ml = weakness.detect_weakness({"reading": 7.0, "listening": 7.0, "writing": 5.0, "speaking": 6.5})
        assert w_ml["cluster"] == 2

    bad_km = MagicMock()
    bad_km.predict.side_effect = RuntimeError("km fail")
    with patch.object(weakness, "_model", bad_km):
        assert weakness.detect_weakness({"reading": 6.0, "writing": 6.0})["cluster"] == -1

    assert weakness._detect_pattern({"reading": 6.0}) == "insufficient_data"
    assert weakness._detect_pattern({"reading": 7.0, "listening": 6.5, "writing": 5.0, "speaking": 7.0}) == "writing_gap"
    assert weakness._detect_pattern({"reading": 7.0, "listening": 6.5, "writing": 7.0, "speaking": 5.0}) == "speaking_gap"
    assert weakness._detect_pattern({"reading": 6.5, "listening": 6.0, "writing": 5.5, "speaking": 6.0}) == "moderate_imbalance"

    with patch("app.ml.weakness.os.path.exists", return_value=False):
        weakness.load_model()
        assert weakness._model is None


def test_predictor_real_model_partial_and_mixed_skills():
    predictor.load_model()
    assert predictor._model is not None

    assert predictor.predict_score({}, 0.0, 0, 7.5) == {"predicted_band": 0.0, "confidence": 0.0}
    assert predictor.predict_score({"reading": 0.0}, 0.0, 0, 7.5) == {"predicted_band": 0.0, "confidence": 0.0}

    for scores in [
        {"mixed": 6.5},
        {"grammar": 6.5},
        {"reading": 6.5},
        {"reading": 6.5, "listening": 6.5},
    ]:
        res = predictor.predict_score(scores, attendance_rate=0.0, days_enrolled=0, target_band=7.5)
        assert res["predicted_band"] == 6.5, f"Unexpected prediction for {scores}: {res}"

    # Non-canonical skill does not crash weakness detector
    weak_mixed = weakness.detect_weakness({"mixed": 6.5})
    assert weak_mixed["pattern"] == "insufficient_data"
    assert weak_mixed["weakest_skill"] == "unknown"
