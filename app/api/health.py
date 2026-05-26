"""Health check endpoint"""
from fastapi import APIRouter
import os

router = APIRouter()


@router.get("/health")
async def health():
    """Health check for monitoring and HF Spaces"""
    from app.core.config import MODEL_DIR, GEMINI_API_KEY
    
    models_available = {
        "score_predictor": os.path.exists(os.path.join(MODEL_DIR, "score_predictor.joblib")),
        "weakness_detector": os.path.exists(os.path.join(MODEL_DIR, "weakness_detector.joblib")),
        "time_estimator": os.path.exists(os.path.join(MODEL_DIR, "time_estimator.joblib")),
    }
    
    return {
        "status": "healthy",
        "service": "tungtung-recommendation",
        "gemini_configured": bool(GEMINI_API_KEY),
        "models": models_available,
        "mode": "ml" if any(models_available.values()) else "heuristic"
    }
