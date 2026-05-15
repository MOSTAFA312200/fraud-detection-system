from fastapi import FastAPI, HTTPException
import joblib
import numpy as np
import pandas as pd
import os
import logging

from pydantic import BaseModel
from typing import List

app = FastAPI()

# ------------------------
# Logging
# ------------------------
logging.basicConfig(level=logging.INFO)


# ------------------------
# Helper response format
# ------------------------
def response(status: str, message: str, data: dict = None):
    return {
        "status": status,
        "message": message,
        "data": data or {}
    }


# ------------------------
# Paths
# ------------------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

model_path = os.path.join(BASE_DIR, "models", "fraud_model.pkl")
threshold_path = os.path.join(BASE_DIR, "models", "threshold.pkl")
features_path = os.path.join(BASE_DIR, "models", "features.pkl")

# ------------------------
# Load artifacts
# ------------------------
model = joblib.load(model_path)
threshold = joblib.load(threshold_path)
features = joblib.load(features_path)


# ------------------------
# Request schema
# ------------------------
class FraudRequest(BaseModel):
    data: List[float]


# ------------------------
# Health check
# ------------------------
@app.get("/")
def home():
    return response(
        status="success",
        message="Fraud Detection API is running"
    )


# ------------------------
# Model info
# ------------------------
@app.get("/model-info")
def model_info():
    return response(
        status="success",
        message="Model information",
        data={
            "n_features": len(features),
            "features": features,
            "threshold": threshold,
            "model_type": str(type(model))
        }
    )


# ------------------------
# Prediction
# ------------------------
@app.post("/predict")
def predict(request: FraudRequest):

    # ------------------------
    # Validation
    # ------------------------
    if len(request.data) != len(features):
        raise HTTPException(
            status_code=400,
            detail=f"Expected {len(features)} features, got {len(request.data)}"
        )

    try:
        # ------------------------
        # Convert to DataFrame (safe inference)
        # ------------------------
        sample = pd.DataFrame([request.data], columns=features)

        # ------------------------
        # Prediction
        # ------------------------
        proba = model.predict_proba(sample)[:, 1][0]
        prediction = 1 if proba > threshold else 0

        # ------------------------
        # Logging
        # ------------------------
        logging.info(f"probability={proba:.6f}, prediction={prediction}")

        # ------------------------
        # Response
        # ------------------------
        return response(
            status="success",
            message="Prediction completed",
            data={
                "probability": float(proba),
                "prediction": int(prediction)
            }
        )

    except Exception as e:
        logging.error(str(e))
        raise HTTPException(
            status_code=500,
            detail="Internal Server Error"
        )

        


