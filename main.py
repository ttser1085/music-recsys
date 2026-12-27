import json
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

ARTIFACTS_DIR = Path('artifacts')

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
            return ForwardResponse(tracks=tracks, model='toppop',
                                   fallback=(model != 'toppop'))
        profile = self.E[known].mean(axis=0)
        profile /= np.linalg.norm(profile)
        scores = self.E @ profile
        scores[known] = -np.inf
        top = np.argpartition(-scores, top_n)[:top_n]
        top = top[np.argsort(-scores[top])]
        return ForwardResponse(tracks=[int(self.item_ids[i]) for i in top],
                               model='content_knn', fallback=False)

@asynccontextmanager
async def lifespan(app: FastAPI):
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
    return app.state.recommender.recommend(req.history, req.model, req.top_n)

@app.get('/popular', response_model=PopularResponse)
def popular(top_n: int = 10) -> PopularResponse:
    rec: Recommender = app.state.recommender
    return PopularResponse(tracks=[int(i) for i in rec.toppop[:top_n]])
