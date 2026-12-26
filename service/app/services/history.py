from sqlalchemy import delete, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import RecommendationHistory
from app.schemas import TrackScore


async def save_history(
    db: AsyncSession,
    owner_id: int,
    user_id: int,
    k: int,
    model_version: str,
    recommendations: list[TrackScore],
) -> RecommendationHistory:
    record = RecommendationHistory(
        owner_id=owner_id,
        user_id=user_id,
        k=k,
        model_version=model_version,
        recommendations=[item.model_dump() for item in recommendations],
    )
    db.add(record)

    try:
        await db.commit()
    except SQLAlchemyError:
        await db.rollback()
        raise

    return record


async def list_history(
    db: AsyncSession,
    owner_id: int,
    user_id: int | None,
    limit: int,
    offset: int,
) -> list[RecommendationHistory]:
    query = select(RecommendationHistory).where(
        RecommendationHistory.owner_id == owner_id
    )
    if user_id is not None:
        query = query.where(RecommendationHistory.user_id == user_id)

    query = query.order_by(
        RecommendationHistory.created_at.desc(),
        RecommendationHistory.id.desc(),
    )
    rows = await db.scalars(query.limit(limit).offset(offset))
    return list(rows.all())

async def delete_history(db: AsyncSession, owner_id: int) -> int:
    try:
        result = await db.execute(
            delete(RecommendationHistory).where(
                RecommendationHistory.owner_id == owner_id
            )
        )
        await db.commit()
    except SQLAlchemyError:
        await db.rollback()
        raise

    return result.rowcount