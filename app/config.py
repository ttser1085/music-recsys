import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class Settings:
    def __init__(self) -> None:
        self.jwt_secret = os.getenv("JWT_SECRET", "")
        self.admin_username = os.getenv("ADMIN_USERNAME", "admin")
        self.admin_password = os.getenv("ADMIN_PASSWORD", "admin")
        self.jwt_ttl_minutes = int(os.getenv("JWT_TTL_MINUTES", "60"))
        self.jwt_algorithm = "HS256"
        self.database_url = os.getenv("DATABASE_URL", "sqlite:///./recsys.db")
        self.artifacts_dir = Path(os.getenv("ARTIFACTS_DIR", str(ROOT / "ml" / "artifacts")))


settings = Settings()
