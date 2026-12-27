import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from datetime import datetime, timezone, timedelta
from app.config import JWT_TTL_MINUTES, JWT_SECRET, JWT_ALGORITHM

bearer = HTTPBearer(auto_error=False)

def create_token(sub: str) -> str:
    payload = {'sub': sub, 'exp': datetime.now(timezone.utc) + timedelta(minutes=JWT_TTL_MINUTES)}
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def get_current_user(creds: HTTPAuthorizationCredentials | None = Depends(bearer)) -> str:
    if creds is None:
        raise HTTPException(status_code=401, detail='Не передан токен')
    try:
        payload = jwt.decode(creds.credentials, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail='Недействительный или просроченный токен')
    return payload['sub']