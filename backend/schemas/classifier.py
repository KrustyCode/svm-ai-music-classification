from typing import Literal

from pydantic import BaseModel


class Prediction(BaseModel):
    label: Literal["AI", "Human"]
    analysed_seconds: float
    processing_ms: float


class Health(BaseModel):
    status: str
    model: str             # "SVM"
    feature: str           # "lfcc"
    model_loaded: bool


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    detail: ErrorDetail
