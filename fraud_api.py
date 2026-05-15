"""
API de Détection de Fraude Bancaire
Endpoint: /predict, /health, /metrics
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Dict
import numpy as np
import joblib
import pandas as pd
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Fraud Detection API",
    description="Système de détection de fraude bancaire",
    version="1.0.0"
)

# Chargement des modèles
model = joblib.load('models/xgboost.pkl')
scaler = joblib.load('models/scaler.pkl')

class Transaction(BaseModel):
    features: List[float] = Field(..., description="29 features (V1-V28, Time, Amount)")

    class Config:
        schema_extra = {
            "example": {
                "features": [0.5] * 29
            }
        }

class PredictionResponse(BaseModel):
    transaction_id: str
    timestamp: str
    is_fraud: bool
    probability: float
    risk_level: str
    model_version: str

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": True}

@app.post("/predict", response_model=PredictionResponse)
async def predict(transaction: Transaction):
    try:
        import uuid
        features = np.array(transaction.features).reshape(1, -1)
        features_scaled = scaler.transform(features)

        probability = float(model.predict_proba(features_scaled)[0, 1])

        if probability > 0.7:
            risk_level = "CRITICAL"
        elif probability > 0.3:
            risk_level = "SUSPICIOUS"
        else:
            risk_level = "NORMAL"

        return PredictionResponse(
            transaction_id=str(uuid.uuid4()),
            timestamp=datetime.now().isoformat(),
            is_fraud=probability > 0.5,
            probability=round(probability, 4),
            risk_level=risk_level,
            model_version="1.0.0"
        )
    except Exception as e:
        logger.error(f"Erreur: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
