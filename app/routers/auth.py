from fastapi import APIRouter, HTTPException

from app.config import ADMIN_PASSWORD, ADMIN_USERNAME, JWT_TTL_MINUTES
from app.schemas import TokenRequest, TokenResponse
from app.security import create_token

router = APIRouter()

@router.post('/token', response_model=TokenResponse)
def token(req: TokenRequest) -> TokenResponse:
    if req.username != ADMIN_USERNAME or req.password != ADMIN_PASSWORD:
        raise HTTPException(status_code=401, detail='Неверные учётные данные')
    return TokenResponse(access_token=create_token(req.username), expires_in=JWT_TTL_MINUTES * 60)