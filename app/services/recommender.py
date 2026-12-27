import json
import numpy as np
from pathlib import Path

from app.schemas import ForwardResponse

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