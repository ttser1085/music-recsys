import os
from pathlib import Path

DATABASE_URL = os.getenv('DATABASE_URL', 'sqlite:///./recsys.db')
ARTIFACTS_DIR = Path(os.getenv('ARTIFACTS_DIR', 'artifacts'))

JWT_SECRET = os.getenv('JWT_SECRET')
if not JWT_SECRET:
    raise RuntimeError('Задайте JWT_SECRET в переменных окружения')
ADMIN_USERNAME = os.getenv('ADMIN_USERNAME', 'admin')
ADMIN_PASSWORD = os.getenv('ADMIN_PASSWORD', 'admin')
JWT_TTL_MINUTES = int(os.getenv('JWT_TTL_MINUTES', '60'))
JWT_ALGORITHM = 'HS256'