import os
from pathlib import Path

import numpy as np
import pytest

ARTIFACTS = Path(__file__).resolve().parent / "fixtures" / "artifacts"
DB_PATH = Path(__file__).resolve().parent / "test.db"

os.environ["JWT_SECRET"] = "test-secret-that-is-long-enough-32"
os.environ["ADMIN_USERNAME"] = "admin"
os.environ["ADMIN_PASSWORD"] = "admin"
os.environ["JWT_TTL_MINUTES"] = "60"
os.environ["DATABASE_URL"] = f"sqlite:///{DB_PATH}"
os.environ["ARTIFACTS_DIR"] = str(ARTIFACTS)


def _write_artifacts() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    np.save(ARTIFACTS / "toppop_item_ids.npy", np.array([5, 4, 3, 2, 1], dtype=np.int64))
    (ARTIFACTS / "model_meta.json").write_text(
        """{
  "models": ["toppop"],
  "catalog_size": 5,
  "train_window_days": 1,
  "test_recall_at_10": {"toppop": 0.2}
}
"""
    )
    catalog = ARTIFACTS / "catalog_embeddings.npz"
    if catalog.exists():
        catalog.unlink()


_write_artifacts()

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from app.db import engine
from app.main import app


@pytest.fixture()
def client() -> TestClient:
    engine.dispose()
    if DB_PATH.exists():
        DB_PATH.unlink()
    config = Config("alembic.ini")
    command.upgrade(config, "head")
    with TestClient(app) as test_client:
        yield test_client
    engine.dispose()
    if DB_PATH.exists():
        DB_PATH.unlink()


@pytest.fixture()
def token(client: TestClient) -> str:
    response = client.post("/token", json={"username": "admin", "password": "admin"})
    assert response.status_code == 200
    return response.json()["access_token"]
