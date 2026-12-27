from fastapi import APIRouter, HTTPException

from app.auth import create_token
from app.config import settings
from app.schemas import TokenRequest, TokenResponse

router = APIRouter()


@router.post("/token", response_model=TokenResponse)
def token(body: TokenRequest) -> TokenResponse:
    if body.username != settings.admin_username or body.password != settings.admin_password:
        raise HTTPException(status_code=401, detail="Неверные учётные данные")
    return TokenResponse(
        access_token=create_token(body.username),
        expires_in=settings.jwt_ttl_minutes * 60,
    )
