---
title: Tungtung Recommendation
emoji: 🏢
colorFrom: green
colorTo: gray
sdk: docker
pinned: false
---

# tungtung-recommendation

AI Recommendation Service for **Lotus English Center** — dự đoán band score, phát hiện kỹ năng yếu, ước thời gian đạt target, và gợi ý bài tập cá nhân hóa.

## Architecture

```
FE (React) → tungtung-be (FastAPI) → tungtung-recommendation (FastAPI + ML + LLM)
                    ↓                              ↓
              PostgreSQL                     Gemini Flash
              (Supabase)
```

## Tech Stack

- **FastAPI** — API server
- **XGBoost** — Score prediction
- **Scikit-learn** — K-Means clustering, feature engineering
- **Gemini Flash** — Personalized tips & learning path narrative
- **FAISS/pgvector** — RAG material retrieval
- **Sentence Transformers** — Text embedding

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Set environment variables
cp .env.example .env
# Edit .env with your GEMINI_API_KEY

# Run server
uvicorn app.main:app --host 0.0.0.0 --port 7860 --reload

# Train models (first time)
python -m training.generate_synthetic_data
python -m training.train_predictor
python -m training.train_weakness
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/recommend` | Generate full recommendation for a student |
| `POST` | `/predict-score` | Score prediction only |
| `POST` | `/detect-weakness` | Weakness detection only |
| `GET`  | `/health` | Health check |

## Deployment

Deployed on **Hugging Face Spaces** (Docker, port 7860).

## Project Structure

```
tungtung-recommendation/
├── app/
│   ├── main.py                     # FastAPI entry
│   ├── api/
│   │   ├── recommendation.py       # POST /recommend
│   │   └── health.py               # Health check
│   ├── core/
│   │   ├── config.py               # Settings
│   │   ├── security.py             # API key validation
│   │   └── cefr_mapping.py         # IELTS ↔ CEFR conversion
│   ├── ml/
│   │   ├── predictor.py            # XGBoost score prediction
│   │   ├── weakness.py             # K-Means weakness detection
│   │   ├── time_estimator.py       # Time-to-target estimation
│   │   └── feature_engineering.py  # Feature extraction
│   ├── llm/
│   │   ├── gemini_client.py        # Gemini Flash wrapper
│   │   └── prompts.py              # Prompt templates
│   └── schemas/
│       ├── request.py              # Request DTOs
│       └── response.py             # Response DTOs
├── models/                          # Trained .joblib artifacts
├── training/
│   ├── generate_synthetic_data.py
│   ├── train_predictor.py
│   ├── train_weakness.py
│   └── evaluate.py
├── Dockerfile
├── requirements.txt
└── README.md
```
