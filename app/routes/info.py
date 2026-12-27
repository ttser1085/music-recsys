from fastapi import APIRouter, Request

from app.recommender import Recommender
from app.schemas import InfoResponse, ModelInfo, ModelsResponse, StatusResponse

router = APIRouter()


@router.get("/info", response_model=InfoResponse)
def info(request: Request) -> InfoResponse:
    recommender: Recommender = request.app.state.recommender
    return InfoResponse(
        service="music-recsys",
        description=(
            "Рекомендация музыкальных треков по истории прослушиваний. "
            "toppop возвращает самые популярные треки и исключает уже прослушанные."
        ),
        models=["toppop"],
        catalog_size=len(recommender.toppop),
    )


@router.get("/health", response_model=StatusResponse)
def health() -> StatusResponse:
    return StatusResponse(status="ok")


@router.get("/models", response_model=ModelsResponse)
def models(request: Request) -> ModelsResponse:
    recommender: Recommender = request.app.state.recommender
    meta = recommender.meta
    return ModelsResponse(
        models=[
            ModelInfo(name="toppop", recall_at_10=float(meta["test_recall_at_10"]["toppop"]))
        ],
        catalog_size=len(recommender.toppop),
        train_window_days=float(meta["train_window_days"]),
    )
