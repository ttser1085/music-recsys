from pydantic import BaseModel, Field
from datetime import datetime

class ForwardRequest(BaseModel):
    history: list[int] = Field(description='ID прослушанных пользователем треков')
    model: str = Field(default='content_knn', pattern='^(content_knn|toppop)$')
    top_n: int = Field(default=10, ge=1, le=100)


class ForwardResponse(BaseModel):
    tracks: list[int]
    model: str
    fallback: bool = Field(description='True, если история неизвестна каталогу и выдан TopPop')


class InfoResponse(BaseModel):
    service: str
    description: str
    models: list[str]
    catalog_size: int


class PopularResponse(BaseModel):
    tracks: list[int]


class HistoryItem(BaseModel):
    id: int
    model: str
    history: list[int]
    tracks: list[int]
    fallback: bool
    created_at: datetime

    model_config = {'from_attributes': True}


class TokenRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = 'bearer'
    expires_in: int = Field(description='Срок действия токена в секундах')