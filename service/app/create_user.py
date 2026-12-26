import asyncio
from getpass import getpass

from app.auth import get_by_username, pwd
from app.db import Session, engine
from app.models import User


async def main() -> None:
    username = input("Логин: ").strip()
    password = getpass("Пароль, минимум 8 символов: ")

    if not username or len(password) < 8:
        raise SystemExit("Нужны непустой логин и пароль минимум из 8 символов")

    try:
        async with Session() as db:
            if await get_by_username(db, username) is not None:
                print("Учётная запись уже существует")
                return

            user = User(username=username, hashed_password=pwd.hash(password))
            db.add(user)
            await db.commit()
            print("Учётная запись создана:", username)
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())