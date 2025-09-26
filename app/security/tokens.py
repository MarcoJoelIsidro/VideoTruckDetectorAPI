from datetime import datetime, timedelta, timezone
from jose import jwt, JWTError
from fastapi import HTTPException, status
from ..config import settings

ALGO = "HS256"

def create_token():
    now = datetime.now(timezone.utc)
    end_day = now + timedelta(minutes=settings.access_token_expire_minutes)
    payload = {"sub": "local-client", "exp": end_day}
    return jwt.encode(payload, settings.secret_key, algorithm=ALGO), end_day

def verify_token(token: str):
    try:
        jwt.decode(token, settings.secret_key, algorithms=[ALGO])
        return True
    except JWTError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")
