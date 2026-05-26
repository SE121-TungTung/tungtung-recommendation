from fastapi import Header, HTTPException
from app.core.config import INTERNAL_API_KEY


def verify_api_key(x_api_key: str = Header(None)):
    """Validate internal API key for service-to-service calls"""
    if INTERNAL_API_KEY and INTERNAL_API_KEY != "dev-key":
        if x_api_key != INTERNAL_API_KEY:
            raise HTTPException(status_code=403, detail="Invalid API key")
    return True
