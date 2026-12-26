from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.auth import current_user
from app.db import get_session
from app.dependencies import get_recommender
from app.models import User
from app.schemas import (
    DeleteHistoryOut,
    ErrorResponse,
    ForwardRequest,
    ForwardResponse,
    HealthResponse,
    HistoryItem,
    InfoResponse,
    TrackScore,
)
from app.services.history import delete_history, list_history, save_history
from app.services.recommender import Recommender, UnknownUserError

router = APIRouter()

ModelDep = Annotated[Recommender, Depends(get_recommender)]
SessionDep = Annotated[AsyncSession, Depends(get_session)]
OwnerDep = Annotated[User, Depends(current_user)]


@router.get("/info", response_model=InfoResponse, tags=["Сервис"])
async def info(model: ModelDep) -> InfoResponse:
    return InfoResponse(
        name="Music Recommender",
        task="Рекомендация новых треков по истории прослушиваний",
        model="UserKNN - Popular - ArtistPop - LogisticRegression",
        model_version=model.version,
        known_users=len(model.user_to_idx),
        catalog_size=len(model.item_ids),
        limitations=[
            "Доступны только пользователи из обучающей матрицы",
            "Рекомендации ограничены каталогом модели",
            "Ранее прослушанные треки исключаются",
            "Балл ранжирования не является вероятностью интереса",
        ],
    )


@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["Сервис"],
    summary="Проверить готовность модели и базы данных",
    responses={
        503: {"model": ErrorResponse, "description": "Модель или база данных недоступна"},
    },
)
async def health(model: ModelDep, db: SessionDep) -> HealthResponse:
    try:
        await db.execute(text("SELECT 1"))
    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail="База данных недоступна",
        ) from error

    return HealthResponse(status="ok", model_version=model.version)


@router.post(
    "/forward",
    response_model=ForwardResponse,
    status_code=201,
    tags=["Рекомендации"],
    summary="Получить рекомендации и сохранить историю",
    responses={
        401: {"model": ErrorResponse, "description": "Требуется действительный токен"},
        404: {"model": ErrorResponse, "description": "Пользователь неизвестен модели"},
        503: {"model": ErrorResponse, "description": "Модель недоступна"},
    },
)
async def forward(
    body: ForwardRequest,
    model: ModelDep,
    owner: OwnerDep,
    db: SessionDep,
) -> ForwardResponse:
    try:
        recommendations = await run_in_threadpool(
            model.get_recommendations, body.user_id, body.k
        )
    except UnknownUserError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error

    tracks = [TrackScore.model_validate(item) for item in recommendations]
    record = await save_history(
        db,
        owner.id,
        body.user_id,
        body.k,
        model.version,
        tracks,
    )

    return ForwardResponse(
        history_id=record.id,
        user_id=body.user_id,
        model_version=model.version,
        recommendations=tracks,
    )


@router.get(
    "/history",
    response_model=list[HistoryItem],
    tags=["История"],
    summary="Посмотреть свою историю рекомендаций",
    responses={
        401: {"model": ErrorResponse, "description": "Требуется действительный токен"},
    },
)
async def history(
    owner: OwnerDep,
    db: SessionDep,
    user_id: int | None = Query(default=None, ge=0, le=2**63 - 1),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[HistoryItem]:
    records = await list_history(db, owner.id, user_id, limit, offset)
    return [HistoryItem.model_validate(record) for record in records]


@router.delete(
    "/history",
    response_model=DeleteHistoryOut,
    tags=["История"],
    summary="Удалить всю свою историю рекомендаций",
    responses={
        401: {"model": ErrorResponse, "description": "Требуется действительный токен"},
    },
)
async def clear_history(owner: OwnerDep, db: SessionDep) -> DeleteHistoryOut:
    deleted_count = await delete_history(db, owner.id)
    return DeleteHistoryOut(deleted_count=deleted_count)