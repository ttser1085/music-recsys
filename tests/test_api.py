from datetime import datetime, timedelta, timezone

import jwt
from fastapi.testclient import TestClient

from tests.conftest import DB_PATH


def test_info(client: TestClient) -> None:
    response = client.get("/info")
    assert response.status_code == 200
    body = response.json()
    assert body["service"] == "music-recsys"
    assert body["models"] == ["toppop"]
    assert body["catalog_size"] == 5


def test_forward(client: TestClient) -> None:
    response = client.post(
        "/forward",
        json={"history": [1], "model": "toppop", "top_n": 2},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "toppop"
    assert body["tracks"] == [5, 4]


def test_forward_validation_error(client: TestClient) -> None:
    response = client.post("/forward", json={"history": [1], "model": "unknown", "top_n": 2})
    assert response.status_code == 422


def test_history_requires_valid_token(client: TestClient) -> None:
    client.post("/forward", json={"history": [1], "model": "toppop", "top_n": 2})
    missing = client.delete("/history")
    assert missing.status_code == 401
    bad = client.delete("/history", headers={"Authorization": "Bearer broken"})
    assert bad.status_code == 401
    expired = jwt.encode(
        {"sub": "admin", "exp": datetime.now(timezone.utc) - timedelta(minutes=1)},
        "test-secret-that-is-long-enough-32",
        algorithm="HS256",
    )
    stale = client.delete("/history", headers={"Authorization": f"Bearer {expired}"})
    assert stale.status_code == 401
    assert client.get("/history").json() != []


def test_history_pages_and_filter(client: TestClient) -> None:
    for _ in range(3):
        client.post("/forward", json={"history": [1], "model": "toppop", "top_n": 1})
    client.post("/forward", json={"history": [2], "model": "toppop", "top_n": 1})

    first = client.get("/history", params={"limit": 2, "offset": 0, "model": "toppop"}).json()
    second = client.get("/history", params={"limit": 2, "offset": 2, "model": "toppop"}).json()
    assert [row["id"] for row in first] == [1, 2]
    assert [row["id"] for row in second] == [3, 4]
    assert client.get("/history", params={"model": "toppop", "limit": 0}).status_code == 422
    assert client.get("/history", params={"offset": -1}).status_code == 422
    assert client.get("/history", params={"model": "toppop", "offset": 10}).json() == []


def test_delete_history_and_restart(client: TestClient, token: str) -> None:
    client.post("/forward", json={"history": [2], "model": "toppop", "top_n": 1})
    deleted = client.delete("/history", headers={"Authorization": f"Bearer {token}"})
    assert deleted.status_code == 200
    assert client.get("/history").json() == []

    client.post("/forward", json={"history": [2], "model": "toppop", "top_n": 1})
    with TestClient(client.app) as restarted:
        rows = restarted.get("/history").json()
    assert len(rows) == 1
    assert rows[0]["history"] == [2]
    assert DB_PATH.exists()


def test_missing_history_item(client: TestClient) -> None:
    response = client.get("/history/999")
    assert response.status_code == 404
