from typing import Any

from pydantic import BaseModel

class PredictionRequest(BaseModel):
    features: dict[str, Any]

class PredictionResponse(BaseModel):
    fraud_score: float
    decision: str