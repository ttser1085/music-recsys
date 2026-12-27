import json
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

import os
from datetime import datetime, timezone
from sqlalchemy import JSON, DateTime, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from datetime import timedelta

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

ARTIFACTS_DIR = Path(os.getenv('ARTIFACTS_DIR', 'artifacts'))
DATABASE_URL = os.getenv('DATABASE_URL', 'sqlite:///./recsys.db')
JWT_SECRET = os.getenv('JWT_SECRET')
if not JWT_SECRET:
    raise RuntimeError('Задайте JWT_SECRET в переменных окружения')

ADMIN_USERNAME = os.getenv('ADMIN_USERNAME', 'admin')
ADMIN_PASSWORD = os.getenv('ADMIN_PASSWORD', 'admin')
JWT_TTL_MINUTES = int(os.getenv('JWT_TTL_MINUTES', '60'))
ALGORITHM = 'HS256'

engine = create_engine(DATABASE_URL, connect_args={'check_same_thread': False} if DATABASE_URL.startswith('sqlite') else {})
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)

bearer = HTTPBearer(auto_error=False)


class Base(DeclarativeBase):
    pass


class PredictionRecord(Base):
    __tablename__ = 'predictions'

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    model: Mapped[str] = mapped_column(String(32))
    history: Mapped[list[int]] = mapped_column(JSON)
    tracks: Mapped[list[int]] = mapped_column(JSON)
    fallback: Mapped[bool]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class HistoryItem(BaseModel):
    id: int
    model: str
    history: list[int]
    tracks: list[int]
    fallback: bool
    created_at: datetime

    model_config = {'from_attributes': True}


class TokenRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = 'bearer'
    expires_in: int = Field(description='Срок действия токена в секундах')


class ForwardRequest(BaseModel):
    history: list[int] = Field(description='ID прослушанных пользователем треков')
    model: str = Field(default='content_knn', pattern='^(content_knn|toppop)$')
    top_n: int = Field(default=10, ge=1, le=100)


class ForwardResponse(BaseModel):
    tracks: list[int]
    model: str
    fallback: bool = Field(description='True, если история неизвестна каталогу и выдан TopPop')


class InfoResponse(BaseModel):
    service: str
    description: str
    models: list[str]
    catalog_size: int


class PopularResponse(BaseModel):
    tracks: list[int]


class Recommender:
    def __init__(self, artifacts_dir: Path):
        self.meta = json.loads((artifacts_dir / 'model_meta.json').read_text())
        self.toppop = np.load(artifacts_dir / 'toppop_item_ids.npy')
        d = np.load(artifacts_dir / 'catalog_embeddings.npz')
        self.item_ids = d['item_ids']
        self.E = d['embeddings']
        self.id2idx = {int(i): k for k, i in enumerate(self.item_ids)}

    def recommend(self, history: list[int], model: str, top_n: int) -> ForwardResponse:
        known = [self.id2idx[i] for i in history if i in self.id2idx]
        if model == 'toppop' or not known:
            seen = set(history)
            tracks = [int(i) for i in self.toppop if i not in seen][:top_n]
            return ForwardResponse(tracks=tracks, model='toppop', fallback=(model != 'toppop'))
        profile = self.E[known].mean(axis=0)
        profile /= np.linalg.norm(profile)
        scores = self.E @ profile
        scores[known] = -np.inf
        top = np.argpartition(-scores, top_n)[:top_n]
        top = top[np.argsort(-scores[top])]
        return ForwardResponse(tracks=[int(self.item_ids[i]) for i in top], model='content_knn', fallback=False)


def create_token(sub: str) -> str:
    payload = {'sub': sub, 'exp': datetime.now(timezone.utc) + timedelta(minutes=JWT_TTL_MINUTES)}
    return jwt.encode(payload, JWT_SECRET, algorithm=ALGORITHM)


def get_current_user(creds: HTTPAuthorizationCredentials | None = Depends(bearer)) -> str:
    if creds is None:
        raise HTTPException(status_code=401, detail='Не передан токен')
    try:
        payload = jwt.decode(creds.credentials, JWT_SECRET, algorithms=[ALGORITHM])
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail='Недействительный или просроченный токен')
    return payload['sub']


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(engine)
    app.state.recommender = Recommender(ARTIFACTS_DIR)
    yield

app = FastAPI(title='Music RecSys', lifespan=lifespan)

@app.get('/info', response_model=InfoResponse)
def info() -> InfoResponse:
    rec: Recommender = app.state.recommender
    return InfoResponse(
      service='music-recsys',
      description='Рекомендация музыкальных треков: top-N по истории прослушиваний. '
                  'ContentKNN по аудио-эмбеддингам треков (Yambda), fallback — TopPop.',
      models=rec.meta['models'],
      catalog_size=len(rec.item_ids),
    )

@app.get('/health')
def health() -> dict[str, str]:
    return {'status': 'ok'}

@app.post('/forward', response_model=ForwardResponse)
def forward(req: ForwardRequest) -> ForwardResponse:
    resp = app.state.recommender.recommend(req.history, req.model, req.top_n)
    with SessionLocal() as s:
        s.add(PredictionRecord(model=resp.model, history=req.history,
                               tracks=resp.tracks, fallback=resp.fallback))
        s.commit()
    return resp

@app.get('/popular', response_model=PopularResponse)
def popular(top_n: int = 10) -> PopularResponse:
    rec: Recommender = app.state.recommender
    return PopularResponse(tracks=[int(i) for i in rec.toppop[:top_n]])

@app.get('/history', response_model=list[HistoryItem])
def history() -> list[PredictionRecord]:
    with SessionLocal() as s:
        return s.query(PredictionRecord).order_by(PredictionRecord.id).all()

@app.post('/token', response_model=TokenResponse)
def token(req: TokenRequest) -> TokenResponse:
    if req.username != ADMIN_USERNAME or req.password != ADMIN_PASSWORD:
        raise HTTPException(status_code=401, detail='Неверные учётные данные')
    return TokenResponse(access_token=create_token(req.username), expires_in=JWT_TTL_MINUTES * 60)

@app.delete('/history')
def delete_history(user: str = Depends(get_current_user)) -> dict[str, str]:
    with SessionLocal() as s:
        s.query(PredictionRecord).delete()
        s.commit()
    return {'status': 'ok'}
