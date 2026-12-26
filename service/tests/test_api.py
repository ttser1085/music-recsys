from datetime import UTC, datetime, timedelta
import os

import jwt
import pytest


def auth_headers(client, accounts, username="test_a"):
    response = client.post(
        "/auth/token",
        data={"username": username, "password": accounts.password},
    )
    assert response.status_code == 200
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def recommend(client, headers, user_id, k):
    response = client.post(
        "/forward",
        headers=headers,
        json={"user_id": user_id, "k": k},
    )
    assert response.status_code == 201
    result = response.json()
    assert len(result["recommendations"]) == k
    return result


def read_history(client, headers, **params):
    response = client.get("/history", headers=headers, params=params)
    assert response.status_code == 200
    return response.json()


def test_info(client):
    response = client.get("/info")
    assert response.status_code == 200
    data = response.json()
    assert data["model_version"] == "recsys-logreg-v1"
    assert data["task"]
    assert data["known_users"] > 0
    assert data["catalog_size"] > 0


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@pytest.mark.parametrize(
    "method,path,body",
    [
        ("POST", "/forward", {"user_id": 1400, "k": 10}),
        ("GET", "/history", None),
        ("DELETE", "/history", None),
    ],
)
def test_missing_token(client, method, path, body):
    response = client.request(method, path, json=body)
    assert response.status_code == 401
    assert response.headers["www-authenticate"].lower() == "bearer"


def test_wrong_password(client, accounts):
    response = client.post(
        "/auth/token",
        data={"username": "test_a", "password": "wrong"},
    )
    assert response.status_code == 401


@pytest.mark.parametrize("kind", ["invalid", "expired"])
def test_invalid_token(client, accounts, kind):
    token = "not-a-token"
    if kind == "expired":
        token = jwt.encode(
            {
                "sub": str(accounts.a_id),
                "exp": datetime.now(UTC) - timedelta(minutes=1),
            },
            os.environ["JWT_SECRET"],
            algorithm="HS256",
        )

    response = client.get(
        "/history",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 401


@pytest.mark.parametrize("k", [0, 51])
def test_invalid_k(client, accounts, k):
    response = client.post(
        "/forward",
        headers=auth_headers(client, accounts),
        json={"user_id": 1400, "k": k},
    )
    assert response.status_code == 422


def test_unknown_listener(client, accounts):
    response = client.post(
        "/forward",
        headers=auth_headers(client, accounts),
        json={"user_id": 99999999999, "k": 10},
    )
    assert response.status_code == 404


def test_history_and_owner_isolation(client, accounts):
    headers_a = auth_headers(client, accounts, "test_a")
    headers_b = auth_headers(client, accounts, "test_b")

    first = recommend(client, headers_a, 1400, 3)
    second = recommend(client, headers_a, 2600, 5)
    foreign = recommend(client, headers_b, 1400, 2)

    records_a = read_history(client, headers_a)
    assert [row["id"] for row in records_a] == [
        second["history_id"],
        first["history_id"],
    ]

    records_b = read_history(client, headers_b)
    assert [row["id"] for row in records_b] == [foreign["history_id"]]

    page = read_history(client, headers_a, limit=1, offset=0)
    assert [row["id"] for row in page] == [second["history_id"]]

    page = read_history(client, headers_a, limit=1, offset=1)
    assert [row["id"] for row in page] == [first["history_id"]]
    assert page[0]["recommendations"] == first["recommendations"]
    assert page[0]["model_version"] == first["model_version"]

    filtered = read_history(client, headers_a, user_id=1400)
    assert [row["id"] for row in filtered] == [first["history_id"]]
    assert read_history(client, headers_a, user_id=4900) == []

    response = client.delete("/history", headers=headers_b)
    assert response.status_code == 200
    assert response.json() == {"deleted_count": 1}
    assert read_history(client, headers_b) == []

    remaining = read_history(client, headers_a)
    assert [row["id"] for row in remaining] == [
        second["history_id"],
        first["history_id"],
    ]

    response = client.delete("/history", headers=headers_a)
    assert response.status_code == 200
    assert response.json() == {"deleted_count": 2}
    assert read_history(client, headers_a) == []