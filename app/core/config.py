import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
INTERNAL_API_KEY = os.getenv("INTERNAL_API_KEY", "dev-key")

# Model paths
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "models")
PREDICTOR_MODEL_PATH = os.path.join(MODEL_DIR, "score_predictor.joblib")
WEAKNESS_MODEL_PATH = os.path.join(MODEL_DIR, "weakness_detector.joblib")
TIME_ESTIMATOR_MODEL_PATH = os.path.join(MODEL_DIR, "time_estimator.joblib")

if not GEMINI_API_KEY:
    print("WARNING: GEMINI_API_KEY not set. LLM features will be disabled.")
