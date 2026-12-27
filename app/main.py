from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import settings
from app.recommender import Recommender
from app.routes import forward, history, info, token


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if not settings.jwt_secret:
        raise RuntimeError("Задайте JWT_SECRET в переменных окружения")
    app.state.recommender = Recommender(settings.artifacts_dir)
    yield


app = FastAPI(
    title="Music RecSys",
    description="Рекомендации треков по истории прослушиваний.",
    lifespan=lifespan,
)
app.include_router(info.router)
app.include_router(token.router)
app.include_router(forward.router)
app.include_router(history.router)
