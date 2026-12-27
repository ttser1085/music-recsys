from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ModelName = Literal["toppop"]


class TokenRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int = Field(description="Срок действия токена в секундах")


class ForwardRequest(BaseModel):
    history: list[int] = Field(description="ID прослушанных треков")
    model: ModelName = "toppop"
    top_n: int = Field(default=10, ge=1, le=100)


class ForwardResponse(BaseModel):
    tracks: list[int]
    model: ModelName


class InfoResponse(BaseModel):
    service: str
    description: str
    models: list[str]
    catalog_size: int


class ModelInfo(BaseModel):
    name: str
    recall_at_10: float


class ModelsResponse(BaseModel):
    models: list[ModelInfo]
    catalog_size: int
    train_window_days: float


class HistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    model: str
    history: list[int]
    tracks: list[int]
    created_at: datetime


class StatusResponse(BaseModel):
    status: str
