from fastapi import APIRouter, Depends, Request, Query
from sqlalchemy.orm import Session
from typing import Literal

from app.database import get_db
from app.models import PredictionRecord
from app.schemas import ForwardRequest, ForwardResponse, HistoryItem
from app.security import get_current_user

router = APIRouter()

@router.post('/forward', response_model=ForwardResponse)
def forward(req: ForwardRequest, request: Request, db: Session = Depends(get_db)) -> ForwardResponse:
    resp = request.app.state.recommender.recommend(req.history, req.model, req.top_n)
    db.add(PredictionRecord(model=resp.model, history=req.history, tracks=resp.tracks, fallback=resp.fallback))
    db.commit()
    return resp

@router.get('/history', response_model=list[HistoryItem])
def history(
        db: Session = Depends(get_db),
        limit: int = Query(default=100, gt=0),
        offset: int = Query(default=0, ge=0),
        model: Literal['content_knn', 'toppop'] | None = None,
) -> list[PredictionRecord]:
    q = db.query(PredictionRecord)
    if model is not None:
      q = q.filter(PredictionRecord.model == model)
    return q.order_by(PredictionRecord.id).limit(limit).offset(offset).all()

@router.delete('/history')
def delete_history(db: Session = Depends(get_db), user: str = Depends(get_current_user)) -> dict[str, str]:
    db.query(PredictionRecord).delete()
    db.commit()
    return {'status': 'ok'}