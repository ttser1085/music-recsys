from fastapi import APIRouter, Request

from app.schemas import InfoResponse, PopularResponse
from app.services.recommender import Recommender

router = APIRouter()

@router.get('/info', response_model=InfoResponse)
def info(request: Request) -> InfoResponse:
    rec: Recommender = request.app.state.recommender
    return InfoResponse(
        service='music-recsys',
        description='Рекомендация музыкальных треков: top-N по истории прослушиваний. '
                  'ContentKNN по аудио-эмбеддингам треков (Yambda), fallback — TopPop.',
        models=rec.meta['models'],
        catalog_size=len(rec.item_ids),
    )

@router.get('/health')
def health() -> dict[str, str]:
    return {'status': 'ok'}

@router.get('/popular', response_model=PopularResponse)
def popular(request: Request, top_n: int = 10) -> PopularResponse:
    rec: Recommender = request.app.state.recommender
    return PopularResponse(tracks=[int(i) for i in rec.toppop[:top_n]])