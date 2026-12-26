import json
import os
from pathlib import Path

from dotenv import load_dotenv
import numpy as np
import pytest

from app.services.recommender import Recommender

SERVICE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(SERVICE_DIR / ".env")

ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR") or "artifacts")
if not ARTIFACTS_DIR.is_absolute():
    ARTIFACTS_DIR = SERVICE_DIR / ARTIFACTS_DIR

CASES = json.loads(
    (ARTIFACTS_DIR / "reference_recommendations.json").read_text(
        encoding="utf-8"
    )
)


@pytest.fixture(scope="module")
def model() -> Recommender:
    return Recommender(ARTIFACTS_DIR)


@pytest.mark.parametrize(
    "case",
    CASES,
    ids=[str(case["user_id"]) for case in CASES],
)
def test_recommendations_match_notebook(model: Recommender, case):
    actual = model.get_recommendations(case["user_id"], case["k"])
    expected = case["recommendations"]

    track_ids = [item.track_id for item in actual]
    scores = [item.score for item in actual]

    assert track_ids == [item["track_id"] for item in expected]

    np.testing.assert_allclose(
        scores,
        [item["score"] for item in expected],
        rtol=1e-5,
        atol=1e-6,
    )

    assert len(track_ids) == len(set(track_ids))
    assert np.isfinite(scores).all()

    user_idx = model.user_to_idx[case["user_id"]]
    seen_indices = model.seen[user_idx].indices
    seen_ids = set(model.item_ids[seen_indices].tolist())

    assert seen_ids.isdisjoint(track_ids)