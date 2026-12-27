from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import ARTIFACTS_DIR
from app.routers import auth, info, recommend
from app.services.recommender import Recommender


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.recommender = Recommender(ARTIFACTS_DIR)
    yield


app = FastAPI(title='Music RecSys', lifespan=lifespan)
app.include_router(info.router)
app.include_router(recommend.router)
app.include_router(auth.router)