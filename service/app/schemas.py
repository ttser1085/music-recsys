from pydantic import BaseModel, ConfigDict, Field
from datetime import datetime

class ForwardRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: int = Field(ge=0, strict=True, examples=[1400])
    k: int = Field(default=10, ge=1, le=50, strict=True)


class TrackScore(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    track_id: int
    score: float = Field(description="Балл ранжирования, не вероятность интереса")


class ForwardResponse(BaseModel):
    history_id: int
    user_id: int
    model_version: str
    recommendations: list[TrackScore]


class InfoResponse(BaseModel):
    name: str
    task: str
    model: str
    model_version: str
    known_users: int
    catalog_size: int
    limitations: list[str]


class HealthResponse(BaseModel):
    status: str
    model_version: str


class ErrorResponse(BaseModel):
    detail: str

class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"

class HistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    k: int
    model_version: str
    recommendations: list[TrackScore]
    created_at: datetime

class DeleteHistoryOut(BaseModel):
    deleted_count: int = Field(ge=0)