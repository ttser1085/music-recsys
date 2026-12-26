from dataclasses import dataclass
from pathlib import Path
import json

import joblib
import numpy as np
import polars as pl
from scipy.sparse import csr_matrix, load_npz
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits


@dataclass(frozen=True)
class Recommendation:
    track_id: int
    score: float


class UnknownUserError(LookupError):
    pass


class Recommender:
    def __init__(self, artifacts_dir: str | Path):
        folder = Path(artifacts_dir)
        manifest = json.loads((folder / "manifest.json").read_text())
        bundle = joblib.load(folder / "linear_model.joblib")

        self.version = manifest["model_version"]
        self.model = bundle["model"]
        self.features = bundle["features"]
        self.n_neighbors = manifest["knn_neighbors"]
        self.limits = manifest["candidate_limits"]

        users = pl.read_parquet(folder / "user_index.parquet").sort("user_idx")
        items = pl.read_parquet(folder / "item_index.parquet").sort("item_idx")
        self.user_to_idx = dict(users.select("uid", "user_idx").iter_rows())
        self.item_ids = items["item_id"].to_numpy()

        self.matrix = load_npz(folder / "user_item_binary.npz").tocsr()
        self.seen = load_npz(folder / "seen.npz").tocsr()
        self.item_artist = load_npz(folder / "item_artist.npz").tocsr()

        if self.matrix.shape != self.seen.shape:
            raise ValueError("Размеры матрицы и маски прослушанного различаются")
        if self.item_artist.shape[0] != self.matrix.shape[1]:
            raise ValueError("Матрица артистов не соответствует каталогу")
        if self.features != manifest["features"]:
            raise ValueError("Порядок признаков не соответствует manifest")

        with np.load(folder / "popularity_scores.npz") as popularity:
            self.pop7 = popularity["pop7"]
            self.pop30 = popularity["pop30"]

        self.popular_ranking = np.lexsort((np.arange(self.pop7.size), -self.pop7))
        self.log_pop7 = np.log1p(self.pop7)
        self.log_pop30 = np.log1p(self.pop30)
        self.log_listeners = np.log1p(self.matrix.getnnz(axis=0)).astype(np.float32)

        self.artist_profile = normalize(
            self.matrix @ self.item_artist, norm="l1", axis=1
        ).tocsr()
        self.artist_to_items = self.item_artist.T.tocsr()

        self.neighbors = NearestNeighbors(
            n_neighbors=min(self.n_neighbors + 1, self.matrix.shape[0]),
            metric="cosine",
            algorithm="brute",
            n_jobs=2,
        ).fit(self.matrix)

    def _select_unseen(
        self, scores: np.ndarray, blocked: np.ndarray, k: int
    ) -> np.ndarray:
        scores = scores.copy()
        scores[blocked] = -np.inf
        take = min(k, scores.size)
        top = np.argpartition(-scores, take - 1)[:take]
        top = top[np.isfinite(scores[top]) & (scores[top] > 0)]
        top = top[np.lexsort((top, -scores[top]))]

        if top.size < k:
            fallback = self.popular_ranking[
                ~np.isin(self.popular_ranking, np.r_[blocked, top])
            ]
            top = np.r_[top, fallback[:k - top.size]]

        return top.astype(np.int64)

    def _knn_candidates(
        self, user_idx: int, blocked: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        distances, neighbors = self.neighbors.kneighbors(self.matrix[user_idx])
        neighbors = neighbors[0]
        similarity = np.clip(1 - distances[0], 0, 1).astype(np.float32)
        valid = (neighbors != user_idx) & (similarity > 1e-8)

        neighbors = neighbors[valid][:self.n_neighbors]
        similarity = similarity[valid][:self.n_neighbors]
        weights = similarity / similarity.sum() if similarity.size else similarity

        coordinates = np.zeros(neighbors.size, dtype=int), neighbors
        weighted_neighbors = csr_matrix(
            (weights, coordinates), shape=(1, self.matrix.shape[0])
        )
        scores = (weighted_neighbors @ self.matrix).toarray().ravel()
        selected = self._select_unseen(scores, blocked, self.limits["knn"])

        return selected, scores[selected]

    def _candidate_features(
        self, user_idx: int
    ) -> tuple[np.ndarray, np.ndarray]:
        blocked = self.seen[user_idx].indices
        knn_items, knn_scores = self._knn_candidates(user_idx, blocked)

        popular_items = self.popular_ranking[
            ~np.isin(self.popular_ranking, blocked)
        ][:self.limits["popular"]]

        artist_scores = (
            self.artist_profile[user_idx] @ self.artist_to_items
        ).toarray().ravel()
        artist_items = self._select_unseen(
            artist_scores * self.log_pop7, blocked, self.limits["artist"]
        )

        candidates = np.unique(
            np.concatenate([knn_items, popular_items, artist_items])
        )
        score_map = dict(zip(knn_items.tolist(), knn_scores.tolist()))
        rank_map = {
            int(item): 1 / (rank + 1)
            for rank, item in enumerate(knn_items)
        }
        affinity = (
            self.item_artist[candidates] @ self.artist_profile[user_idx].T
        ).toarray().ravel()
        pop7 = self.log_pop7[candidates]

        features = pl.DataFrame({
            "knn_top200_score": np.array(
                [score_map.get(int(i), 0) for i in candidates], dtype=np.float32
            ),
            "knn_reciprocal_rank": np.array(
                [rank_map.get(int(i), 0) for i in candidates], dtype=np.float32
            ),
            "log_pop7": pop7,
            "log_pop30": self.log_pop30[candidates],
            "log_item_listeners": self.log_listeners[candidates],
            "artist_affinity": affinity,
            "artist_known": (affinity > 0).astype(np.float32),
            "artist_pop_interaction": affinity * pop7,
        })

        return candidates, features.select(self.features).to_numpy()

    def get_recommendations(
        self, user_id: int, k: int = 10
    ) -> list[Recommendation]:
        if not 1 <= k <= 50:
            raise ValueError("k должен быть от 1 до 50")
        if user_id not in self.user_to_idx:
            raise UnknownUserError(f"Неизвестный user_id: {user_id}")

        with threadpool_limits(limits=2):
            candidates, features = self._candidate_features(self.user_to_idx[user_id])
            if not candidates.size:
                return []
            scores = self.model.decision_function(features).ravel()

        if not np.isfinite(scores).all():
            raise ValueError("Модель вернула некорректные оценки")

        order = np.lexsort((candidates, -scores))[:k]
        return [
            Recommendation(
                track_id=int(self.item_ids[candidates[i]]),
                score=float(scores[i]),
            )
            for i in order
        ]