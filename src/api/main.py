from pathlib import Path
import json

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from src.api.schemas import PredictionRequest, PredictionResponse


BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "models" / "baseline_pipeline.joblib"
FEATURES_PATH = BASE_DIR / "models" / "feature_columns.json"

app = FastAPI(title="PayRisk API", version="0.1.0")

model = None
feature_columns = None


def decision_from_score(score: float) -> str:
    if score < 0.4:
        return "approve"
    if score < 0.8:
        return "review"
    return "block"


@app.on_event("startup")
def load_artifacts() -> None:
    global model, feature_columns

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"Feature list file not found: {FEATURES_PATH}")

    model = joblib.load(MODEL_PATH)

    with open(FEATURES_PATH, "r", encoding="utf-8") as f:
        feature_columns = json.load(f)

@app.get("/")
def root() -> dict:
    return {"message": "PayRisk API is running"}

@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    if model is None or feature_columns is None:
        raise HTTPException(status_code=500, detail="Model artifacts not loaded.")

    input_row = {col: request.features.get(col, None) for col in feature_columns}
    input_df = pd.DataFrame([input_row])

    fraud_score = float(model.predict_proba(input_df)[0][1])
    decision = decision_from_score(fraud_score)

    return PredictionResponse(
        fraud_score=round(fraud_score, 4),
        decision=decision,
    )