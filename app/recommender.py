import json
from pathlib import Path

import numpy as np

from app.schemas import ForwardResponse, ModelName


class Recommender:
    def __init__(self, artifacts_dir: Path) -> None:
        self.meta = json.loads((artifacts_dir / "model_meta.json").read_text())
        self.toppop = np.load(artifacts_dir / "toppop_item_ids.npy")

    def recommend(self, history: list[int], model: ModelName, top_n: int) -> ForwardResponse:
        seen = set(history)
        tracks = [int(item_id) for item_id in self.toppop if int(item_id) not in seen][:top_n]
        return ForwardResponse(tracks=tracks, model=model)
