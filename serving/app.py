"""
FastAPI serving layer — exposes /predict and /health endpoints.
Model is loaded once at startup and kept in memory.

Deploy this on Render free tier — it handles ~750 req/month with zero cost.
"""
import logging
import time
from contextlib import asynccontextmanager
from typing import Any, Optional

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, validator

from config.settings import API_HOST, API_PORT
from serving.model_loader import get_model_and_fe

logger = logging.getLogger(__name__)

# global state — model + feature engineer live here after startup
_model = None
_fe = None
_model_loaded_at = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model at startup, clean up on shutdown."""
    global _model, _fe, _model_loaded_at
    logger.info("Loading model...")
    try:
        _model, _fe = get_model_and_fe()
        _model_loaded_at = time.time()
        logger.info("Model loaded successfully")
    except RuntimeError as e:
        logger.warning(f"Could not load model at startup: {e}")
        logger.warning("Serving will return 503 until a model is trained and registered")
    yield
    # shutdown — nothing to clean up for now
    logger.info("Shutting down serving layer")


app = FastAPI(
    title="MLForge Prediction API",
    description="Automated ML model serving — part of the MLForge MLOps platform",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this for production!
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ---------- Request/Response Models ----------

class PredictionRequest(BaseModel):
    """
    Single or batch prediction request.
    Pass a list of dicts — one dict per row. Column names must match training data.
    """
    data: list[dict[str, Any]]

    class Config:
        json_schema_extra = {
            "example": {
                "data": [{
                    "age": 35,
                    "annual_income": 65000,
                    "loan_amount": 12000,
                    "loan_term_months": 36,
                    "credit_score": 720,
                    "num_credit_lines": 5,
                    "debt_to_income_ratio": 0.25,
                    "employment_years": 7.5,
                    "num_late_payments": 0,
                    "num_inquiries": 2,
                    "home_ownership": "MORTGAGE",
                    "employment_status": "EMPLOYED",
                    "loan_purpose": "DEBT_CONSOLIDATION",
                    "has_cosigner": 0,
                }]
            }
        }


class PredictionResponse(BaseModel):
    predictions: list[int]
    probabilities: list[float]  # probability of positive class
    model_name: str
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_loaded_at: Optional[float]


# ---------- Endpoints ----------

@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check — Render will ping this to keep the service warm."""
    return HealthResponse(
        status="ok",
        model_loaded=_model is not None,
        model_loaded_at=_model_loaded_at,
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Run inference on one or more rows.
    Returns hard predictions (0/1) and probability scores.
    """
    if _model is None or _fe is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Train a model first using the MLForge UI or CLI."
        )

    if not request.data:
        raise HTTPException(status_code=400, detail="Empty data list")

    t0 = time.time()
    try:
        input_df = pd.DataFrame(request.data)
        X_transformed = _fe.transform(input_df)
        preds = _model.predict(X_transformed).tolist()

        if hasattr(_model, "predict_proba"):
            probs = _model.predict_proba(X_transformed)[:, 1].tolist()
        else:
            probs = [float(p) for p in preds]

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=422, detail=f"Prediction failed: {str(e)}")

    latency = round((time.time() - t0) * 1000, 2)

    return PredictionResponse(
        predictions=preds,
        probabilities=[round(p, 4) for p in probs],
        model_name=type(_model).__name__,
        latency_ms=latency,
    )


@app.get("/model/info")
async def model_info():
    """Returns basic info about the currently loaded model."""
    if _model is None:
        raise HTTPException(status_code=503, detail="No model loaded")

    info = {
        "model_type": type(_model).__name__,
        "loaded_at": _model_loaded_at,
        "feature_count": len(_fe._selected_features) if _fe else None,
        "selected_features": _fe._selected_features if _fe else [],
    }

    # include model params if available
    if hasattr(_model, "get_params"):
        info["model_params"] = _model.get_params()

    return info


if __name__ == "__main__":
    uvicorn.run("serving.app:app", host=API_HOST, port=API_PORT, reload=False)
