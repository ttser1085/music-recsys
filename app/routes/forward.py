from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import Prediction
from app.recommender import Recommender
from app.schemas import ForwardRequest, ForwardResponse

router = APIRouter()


@router.post("/forward", response_model=ForwardResponse)
def forward(
    body: ForwardRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> ForwardResponse:
    recommender: Recommender = request.app.state.recommender
    response = recommender.recommend(body.history, body.model, body.top_n)
    db.add(
        Prediction(
            model=response.model,
            history=body.history,
            tracks=response.tracks,
        )
    )
    db.commit()
    return response
