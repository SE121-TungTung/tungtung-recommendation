"""tungtung-recommendation — AI Recommendation Service for Lotus English Center"""
from fastapi import FastAPI
from app.api import recommendation, health

app = FastAPI(
    title="Lotus AI Recommendation Service",
    description="ML + LLM powered IELTS/CEFR recommendation engine",
    version="1.0.0"
)

app.include_router(recommendation.router)
app.include_router(health.router)


@app.get("/")
async def root():
    return {
        "service": "tungtung-recommendation",
        "version": "1.0.0",
        "docs": "/docs"
    }
