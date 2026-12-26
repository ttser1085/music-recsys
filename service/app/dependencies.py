from typing import cast
from fastapi import HTTPException, Request
from app.services.recommender import Recommender


def get_recommender(request: Request) -> Recommender:
    model = getattr(request.app.state, "recommender", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    return cast(Recommender, model)