from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth import get_current_user
from app.db import get_db
from app.models import Prediction
from app.schemas import HistoryItem, ModelName, StatusResponse

router = APIRouter()


@router.get("/history", response_model=list[HistoryItem])
def list_history(
    db: Session = Depends(get_db),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    model: ModelName | None = Query(default=None),
) -> list[Prediction]:
    query = select(Prediction).order_by(Prediction.id)
    if model is not None:
        query = query.where(Prediction.model == model)
    return list(db.scalars(query.offset(offset).limit(limit)))


@router.get("/history/{prediction_id}", response_model=HistoryItem)
def get_history_item(prediction_id: int, db: Session = Depends(get_db)) -> Prediction:
    item = db.get(Prediction, prediction_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Запись не найдена")
    return item


@router.delete("/history", response_model=StatusResponse)
def delete_history(
    db: Session = Depends(get_db),
    user: str = Depends(get_current_user),
) -> StatusResponse:
    db.query(Prediction).delete()
    db.commit()
    return StatusResponse(status="ok")
