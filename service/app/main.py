from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from starlette.concurrency import run_in_threadpool

from app.config import ARTIFACTS_DIR
from app.db import engine
from app.routers.auth import router as auth_router
from app.routers.recommendations import router
from app.services.recommender import Recommender


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.recommender = await run_in_threadpool(
        Recommender, ARTIFACTS_DIR
    )
    try:
        yield
    finally:
        app.state.recommender = None
        await engine.dispose()


app = FastAPI(
    title="Music Recommender API",
    description="Рекомендации музыкальных треков для известных пользователей",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(auth_router)
app.include_router(router)