import asyncio
from dataclasses import dataclass, field
import os
from pathlib import Path
import secrets
import subprocess
import sys

from dotenv import load_dotenv
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import delete
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

SERVICE_DIR = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Accounts:
    a_id: int
    b_id: int
    password: str = field(repr=False)


def checked_test_url() -> str:
    from app.config import DATABASE_URL

    if make_url(DATABASE_URL).database != "recsys_test":
        raise RuntimeError("Для API-тестов разрешена только база recsys_test")
    return DATABASE_URL


@pytest.fixture(scope="session")
def client():
    load_dotenv(SERVICE_DIR / ".env")
    test_url = make_url(os.environ["DATABASE_URL"]).set(database="recsys_test")
    os.environ["DATABASE_URL"] = test_url.render_as_string(hide_password=False)
    os.environ["JWT_SECRET"] = secrets.token_hex(32)

    checked_test_url()
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=SERVICE_DIR,
        check=True,
    )

    from app.main import app

    with TestClient(app) as test_client:
        yield test_client


async def prepare_accounts() -> Accounts:
    from app.auth import pwd
    from app.models import RecommendationHistory, User

    engine = create_async_engine(checked_test_url())
    session = async_sessionmaker(engine, expire_on_commit=False)
    password = secrets.token_urlsafe(24)

    try:
        async with session() as db:
            await db.execute(delete(RecommendationHistory))
            await db.execute(delete(User))

            owner_a = User(
                username="test_a",
                hashed_password=pwd.hash(password),
            )
            owner_b = User(
                username="test_b",
                hashed_password=pwd.hash(password),
            )
            db.add_all([owner_a, owner_b])
            await db.commit()

            return Accounts(owner_a.id, owner_b.id, password)
    finally:
        await engine.dispose()


@pytest.fixture
def accounts(client):
    return asyncio.run(prepare_accounts())