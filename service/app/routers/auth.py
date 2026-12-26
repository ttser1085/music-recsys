from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.auth import get_by_username, make_token, pwd
from app.db import get_session
from app.schemas import ErrorResponse, TokenOut

router = APIRouter(prefix="/auth", tags=["Авторизация"])


@router.post(
    "/token",
    response_model=TokenOut,
    summary="Получить токен доступа",
    responses={
        401: {"model": ErrorResponse, "description": "Неверный логин или пароль"}
    },
)
async def login(
    form: OAuth2PasswordRequestForm = Depends(),
    db: AsyncSession = Depends(get_session),
) -> TokenOut:
    user = await get_by_username(db, form.username)
    if user is None or not await run_in_threadpool(
        pwd.verify, form.password, user.hashed_password
    ):
        raise HTTPException(
            status_code=401,
            detail="Неверный логин или пароль",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return TokenOut(access_token=make_token(str(user.id)))