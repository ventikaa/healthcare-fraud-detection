import os
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, Any
from mangum import Mangum

S3_BUCKET     = os.environ.get("S3_BUCKET", "healthcare-fraud-models")
LOCAL_MODEL   = "/tmp/fraud_model.pkl"
LOCAL_EXPLAINER = "/tmp/explainer.pkl"

_model     = None
_explainer = None

def load_model_local():
    global _model, _explainer
    if _model is not None and _explainer is not None:
        return _model, _explainer
    base = os.path.dirname(os.path.abspath(__file__))
    _model     = joblib.load(os.path.join(base, "models", "fraud_model.pkl"))
    _explainer = joblib.load(os.path.join(base, "models", "explainer.pkl"))
    print("Model loaded from local disk.")
    return _model, _explainer

def load_model_s3():
    global _model, _explainer
    if _model is not None and _explainer is not None:
        return _model, _explainer
    import boto3
    s3 = boto3.client("s3")
    s3.download_file(S3_BUCKET, "models/fraud_model.pkl",  LOCAL_MODEL)
    s3.download_file(S3_BUCKET, "models/explainer.pkl", LOCAL_EXPLAINER)
    _model     = joblib.load(LOCAL_MODEL)
    _explainer = joblib.load(LOCAL_EXPLAINER)
    return _model, _explainer

def get_risk_level(score: float) -> str:
    if score >= 0.75:   return "HIGH"
    elif score >= 0.40: return "MEDIUM"
    else:               return "LOW"

def get_top_shap_features(explainer, features_df, top_n=5):
    shap_values    = explainer.shap_values(features_df)[0]
    feature_impact = pd.Series(shap_values, index=features_df.columns)
    top = feature_impact.abs().sort_values(ascending=False).head(top_n)
    return [
        {
            "feature":    f,
            "shap_value": round(float(feature_impact[f]), 4),
            "direction":  "fraud" if feature_impact[f] > 0 else "legitimate",
            "raw_value":  round(float(features_df[f].values[0]), 4),
        }
        for f in top.index
    ]

api = FastAPI(title="Healthcare Fraud Detection API", version="1.0.0")

api.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class PredictRequest(BaseModel):
    npi:      str
    features: Dict[str, Any]

class PredictResponse(BaseModel):
    npi:               str
    fraud_score:       float
    risk_level:        str
    top_shap_features: list

@api.get("/health")
def health():
    return {"status": "ok", "model": "XGBoost fraud detector v1.0"}

@api.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    if os.environ.get("S3_BUCKET") == "local":
        model, explainer = load_model_local()
    else:
        model, explainer = load_model_s3()

    try:
        features_df = pd.DataFrame([request.features]).fillna(0)
        fraud_score = float(model.predict_proba(features_df)[0][1])
        risk_level  = get_risk_level(fraud_score)
        top_features = get_top_shap_features(explainer, features_df)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {str(e)}")

    return PredictResponse(
        npi=request.npi,
        fraud_score=round(fraud_score, 4),
        risk_level=risk_level,
        top_shap_features=top_features,
    )

handler = Mangum(api)
