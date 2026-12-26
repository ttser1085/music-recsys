from datetime import UTC, datetime, timedelta

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer
from pwdlib import PasswordHash
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import JWT_SECRET
from app.db import get_session
from app.models import User

pwd = PasswordHash.recommended()
ALGO = "HS256"
oauth2 = OAuth2PasswordBearer(tokenUrl="auth/token")


def make_token(sub: str) -> str:
    exp = datetime.now(UTC) + timedelta(minutes=30)
    return jwt.encode({"sub": sub, "exp": exp}, JWT_SECRET, algorithm=ALGO)


async def get_by_username(db: AsyncSession, username: str) -> User | None:
    return await db.scalar(select(User).where(User.username == username))


async def current_user(
    token: str = Depends(oauth2),
    db: AsyncSession = Depends(get_session),
) -> User:
    unauthorized = HTTPException(
        status_code=401,
        detail="Недействительный или просроченный токен",
        headers={"WWW-Authenticate": "Bearer"},
    )

    try:
        payload = jwt.decode(
            token,
            JWT_SECRET,
            algorithms=[ALGO],
            options={"require": ["sub", "exp"]},
        )
        owner_id = int(payload["sub"])
        if not 1 <= owner_id <= 2147483647:
            raise ValueError("Некорректный идентификатор")
    except (jwt.InvalidTokenError, ValueError, TypeError, KeyError) as error:
        raise unauthorized from error

    user = await db.get(User, owner_id)
    if user is None:
        raise unauthorized
    return user