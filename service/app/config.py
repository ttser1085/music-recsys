import os
from pathlib import Path

from dotenv import load_dotenv

SERVICE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(SERVICE_DIR / ".env")

DATABASE_URL = os.environ["DATABASE_URL"]
JWT_SECRET = os.environ["JWT_SECRET"]

ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR") or "artifacts")
if not ARTIFACTS_DIR.is_absolute():
    ARTIFACTS_DIR = SERVICE_DIR / ARTIFACTS_DIR

if len(JWT_SECRET) < 32:
    raise ValueError("JWT_SECRET должен содержать не менее 32 символов")