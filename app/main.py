from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import models
from app.config import ARTIFACTS_DIR
from app.database import Base, engine
from app.routers import auth, info, recommend
from app.services.recommender import Recommender


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(engine)
    app.state.recommender = Recommender(ARTIFACTS_DIR)
    yield


app = FastAPI(title='Music RecSys', lifespan=lifespan)
app.include_router(info.router)
app.include_router(recommend.router)
app.include_router(auth.router)