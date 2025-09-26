from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from ..config import settings
from ..security.tokens import create_token
from loguru import logger

router = APIRouter(prefix="/auth", tags=["auth"])

class TokenReq(BaseModel):
    master_key: str

@router.post("/token")
def get_token(req: TokenReq):
    if req.master_key != settings.master_api_key:
        logger.warning("Invalid master key attempt")
        raise HTTPException(status_code=401, detail="invalid master key")
    token, exp = create_token()
    logger.info("Token issued expiring at {}", exp.isoformat())
    return {"access_token": token, "token_type": "bearer", "expires_at": exp.isoformat()}
