"""Student B - Market Risk Index (MRI) API.

Endpoints: GET /, GET /health, POST /features, POST /predict, GET /model-metadata
"""
from __future__ import annotations

import json
import os
from datetime import timedelta
from pathlib import Path

import httpx
import lightgbm as lgb
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.data_source import SUPPORTED_TOKENS, DataUnavailable, get_daily_ohlcv
from app.features import (
    FEATURE_OWNERS,
    HORIZON,
    OWN_FEATURES,
    add_features,
    mri_from_features,
    risk_level,
)

VERSION = "1.0.0"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
GITHUB_URL = os.getenv("GITHUB_URL", "https://github.com/KD0210/36120-26SP-AT3-studentB-api")

# Other students' API base URLs (set these in Render -> Environment)
PEER_URLS = {
    "A": os.getenv("STUDENT_A_URL", "").rstrip("/"),
    "C": os.getenv("STUDENT_C_URL", "").rstrip("/"),
    "D": os.getenv("STUDENT_D_URL", "").rstrip("/"),
}
PEER_TIMEOUT = float(os.getenv("PEER_TIMEOUT_SECONDS", "10"))

# ---------------------------------------------------------------------------
# Load model once at start-up
# ---------------------------------------------------------------------------
MODEL: lgb.Booster | None = None
METADATA: dict = {}
try:
    MODEL = lgb.Booster(model_file=str(MODELS_DIR / "mri_lightgbm.txt"))
    METADATA = json.loads((MODELS_DIR / "model_metadata.json").read_text())
except Exception as exc:  # keep the API up even if the model is missing
    print(f"[startup] model not loaded: {exc}")

app = FastAPI(
    title="Market Risk Index API (Student B)",
    version=VERSION,
    description="Predicts the Market Risk Index (MRI) of a cryptocurrency 7 days ahead with LightGBM.",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ---------------------------------------------------------------------------
# Request models and error handling
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    token: str = Field(..., examples=["BTC"])
    forecast_horizon: int = Field(HORIZON, examples=[7])


class FeaturesRequest(BaseModel):
    token: str = Field(..., examples=["BTC"])
    history_days: int = Field(0, ge=0, le=365, description="Also return the last N days of features (for charts).")


def error(status: int, message: str, **extra) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": message, **extra})


@app.exception_handler(RequestValidationError)
async def validation_handler(_: Request, exc: RequestValidationError):
    problems = [f"{'.'.join(str(p) for p in e['loc'][1:])}: {e['msg']}" for e in exc.errors()]
    return error(422, "Invalid request body", details=problems,
                 example={"token": "BTC", "forecast_horizon": 7})


@app.exception_handler(Exception)
async def unexpected_handler(_: Request, exc: Exception):
    return error(500, f"Internal error: {exc.__class__.__name__}: {exc}")


def check_token(token: str) -> tuple[str | None, JSONResponse | None]:
    t = (token or "").strip().upper()
    if t not in SUPPORTED_TOKENS:
        return None, error(400, "Unsupported cryptocurrency", supported_tokens=SUPPORTED_TOKENS)
    return t, None


def clean(x):
    """JSON-safe float (NaN -> None)."""
    if x is None:
        return None
    x = float(x)
    return None if np.isnan(x) or np.isinf(x) else round(x, 6)


# ---------------------------------------------------------------------------
# Feature helpers
# ---------------------------------------------------------------------------
def local_feature_frame(token: str) -> tuple[pd.DataFrame, str]:
    raw, source = get_daily_ohlcv(token)
    return add_features(raw), source


def fetch_peer_features(owner: str, token: str) -> dict:
    """Ask another student's /features endpoint. Returns {} if it fails.

    Accepts either {"features": {...}} or a flat JSON of numbers.
    """
    base = PEER_URLS.get(owner)
    if not base:
        return {}
    try:
        r = httpx.post(f"{base}/features", json={"token": token}, timeout=PEER_TIMEOUT)
        r.raise_for_status()
        body = r.json()
        feats = body.get("features", body) if isinstance(body, dict) else {}
        return {k: float(v) for k, v in feats.items()
                if FEATURE_OWNERS.get(k) == owner and isinstance(v, (int, float))}
    except Exception:
        return {}


def assemble_features(token: str) -> dict:
    """Collect the latest value of every model feature.

    Order of preference for each feature:
      1. the owner's API (own features are always computed here)
      2. local calculation from live OHLCV data
      3. missing (NaN) -> LightGBM handles it natively
    """
    needed = ["Return20", "Return5", "Volatility20", "MaxPrice20", "MaxDrawdown",
              "GapRisk", "TrendStrength", "MA5", "MA20", "RelativeVolume"]
    values: dict[str, float] = {}
    sources: dict[str, str] = {}

    for owner in ("A", "C", "D"):
        for k, v in fetch_peer_features(owner, token).items():
            if k in needed:
                values[k], sources[k] = v, f"student_{owner.lower()}_api"

    latest_date, data_source, local = None, None, None
    try:
        frame, data_source = local_feature_frame(token)
        local = frame.iloc[-1]
        latest_date = frame["date"].iloc[-1]
    except DataUnavailable:
        pass

    for k in needed:
        if k in values:
            continue
        if local is not None and pd.notna(local.get(k)):
            values[k], sources[k] = float(local[k]), "computed_locally"
        else:
            values[k], sources[k] = np.nan, "missing"

    # Derived values
    if np.isnan(values["MaxDrawdown"]) and local is not None and not np.isnan(values["MaxPrice20"]):
        values["MaxDrawdown"] = (values["MaxPrice20"] - float(local["close"])) / values["MaxPrice20"]
        sources["MaxDrawdown"] = "derived_from_MaxPrice20"
    values["MRI_t"] = float(mri_from_features(values["Volatility20"], values["MaxDrawdown"],
                                              values["Return20"], values["GapRisk"]))
    sources["MRI_t"] = "missing" if np.isnan(values["MRI_t"]) else "derived"

    return {"values": values, "sources": sources, "as_of": latest_date, "data_source": data_source}


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.api_route("/", methods=["GET", "HEAD"])
def root():
    return {
        "project": "Market Risk Index API",
        "student": "Student B",
        "description": "Predicts the Market Risk Index (MRI, 0-100) of a cryptocurrency 7 days into the future.",
        "algorithm": "LightGBM Regressor",
        "version": VERSION,
        "github": GITHUB_URL,
        "supported_tokens": SUPPORTED_TOKENS,
        "data_sources": ["Kraken public OHLC API", "CoinGecko market_chart API (fallback)"],
        "endpoints": {
            "/": "GET - this overview",
            "/health": "GET - health check",
            "/features": "POST - Student B features (MA5, MA20, TrendStrength). Body: {\"token\": \"BTC\"}",
            "/predict": "POST - MRI prediction. Body: {\"token\": \"BTC\", \"forecast_horizon\": 7}",
            "/model-metadata": "GET - target, algorithm, features and feature importance",
            "/docs": "GET - interactive Swagger documentation",
        },
    }


@app.api_route("/health", methods=["GET", "HEAD"])
def health():
    return {"status": "ok" if MODEL is not None else "degraded",
            "model_loaded": MODEL is not None, "version": VERSION}


@app.post("/features")
def features(req: FeaturesRequest):
    token, err = check_token(req.token)
    if err:
        return err
    try:
        frame, source = local_feature_frame(token)
    except DataUnavailable as exc:
        return error(503, "Market data APIs are currently unavailable", details=str(exc))
    last = frame.iloc[-1]
    body = {
        "token": token,
        "owner": "Student B",
        "as_of": last["date"].strftime("%Y-%m-%d"),
        "data_source": source,
        "features": {k: clean(last[k]) for k in OWN_FEATURES},
    }
    if req.history_days:
        hist = frame.tail(req.history_days)
        body["history"] = [
            {"date": r.date.strftime("%Y-%m-%d"), "close": clean(r.close), "MA5": clean(r.MA5),
             "MA20": clean(r.MA20), "TrendStrength": clean(r.TrendStrength), "MRI": clean(r.MRI_t)}
            for r in hist.itertuples()
        ]
    return body


@app.post("/predict")
def predict(req: PredictRequest):
    token, err = check_token(req.token)
    if err:
        return err
    if req.forecast_horizon != HORIZON:
        return error(400, f"Unsupported forecast_horizon {req.forecast_horizon}. This model predicts {HORIZON} days ahead.",
                     supported_forecast_horizons=[HORIZON])
    if MODEL is None:
        return error(503, "Model is not loaded on the server")

    feats = assemble_features(token)
    cols = METADATA["features"]
    x = pd.DataFrame([[feats["values"].get(c, np.nan) for c in cols]], columns=cols)
    pred = float(np.clip(MODEL.predict(x)[0], 0, 100))

    as_of = feats["as_of"] if feats["as_of"] is not None else pd.Timestamp.utcnow().normalize().tz_localize(None)
    missing = [c for c in cols if feats["sources"].get(c) == "missing"]
    body = {
        "token": token,
        "prediction": round(pred, 2),
        "forecast_horizon": HORIZON,
        "prediction_date": (as_of + timedelta(days=HORIZON)).strftime("%Y-%m-%d"),
        "as_of": as_of.strftime("%Y-%m-%d"),
        "risk_level": risk_level(pred),
        "current_mri": clean(feats["values"]["MRI_t"]),
        "features_used": {c: clean(feats["values"].get(c)) for c in cols},
        "feature_sources": {c: feats["sources"].get(c) for c in cols},
        "data_source": feats["data_source"],
    }
    if missing:
        body["warning"] = (f"{len(missing)} of {len(cols)} features unavailable ({', '.join(missing)}); "
                           "LightGBM used its missing-value handling, so treat this prediction with caution.")
    return body


@app.get("/model-metadata")
def model_metadata():
    if not METADATA:
        return error(503, "Model metadata is not available")
    return METADATA
