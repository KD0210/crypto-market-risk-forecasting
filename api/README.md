# Market Risk Index (MRI) API

Built by **Kanishk Duggal** (Student B) as part of a four-person team project. See the [main README](../README.md) for the full project overview.

| | |
|---|---|
| Deployed API | https://at3-studentb-mri-api.onrender.com |
| Docs | https://at3-studentb-mri-api.onrender.com/docs |

FastAPI service that predicts the **Market Risk Index (MRI, 0–100)** of a cryptocurrency **7 days ahead** using a **LightGBM regressor**.

```
MRI = 100 × (0.40·VRN + 0.30·DRN + 0.20·RRN + 0.10·GRN)
VRN = min(Volatility20 / 0.10, 1)      DRN = min(Drawdown / 0.40, 1)
RRN = min(|min(Return20, 0)| / 0.30, 1) GRN = min(GapRisk / 0.10, 1)
```

## Endpoints

| Method | Path | What it does |
|---|---|---|
| GET | `/` | Project overview, endpoint list, GitHub link |
| GET | `/health` | Health check (`status`, `model_loaded`) |
| POST | `/features` | Student B features: MA5, MA20, TrendStrength |
| POST | `/predict` | MRI prediction for t+7 |
| GET | `/model-metadata` | Target, algorithm, horizon, features, feature importance, test metrics |

### Examples

```bash
curl -X POST https://at3-studentb-mri-api.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"token": "BTC", "forecast_horizon": 7}'
```
```json
{"token": "BTC", "prediction": 35.12, "forecast_horizon": 7, "prediction_date": "2026-11-03",
 "risk_level": "Moderate", "current_mri": 39.65, "features_used": {...}, "feature_sources": {...}}
```

```bash
curl -X POST https://at3-studentb-mri-api.onrender.com/features \
  -H "Content-Type: application/json" -d '{"token": "BTC", "history_days": 0}'
```
```json
{"token": "BTC", "owner": "Student B", "as_of": "2026-10-26",
 "features": {"MA5": 112345.6, "MA20": 110987.2, "TrendStrength": 0.0122}}
```
`history_days` (optional, 0–365) also returns the last N days of close, MA5, MA20, TrendStrength and MRI for charts.

Errors are JSON with an `error` key, e.g. unsupported coin → HTTP 400:
```json
{"error": "Unsupported cryptocurrency", "supported_tokens": ["BTC","ETH","XRP","SOL","DOGE","XLM","TRX","XMR"]}
```

## How `/predict` works

1. Validates `token` and `forecast_horizon` (must be 7).
2. Asks Student A, C and D's `/features` endpoints for their features (URLs set by environment variables).
3. Downloads live daily OHLCV data (Kraken public API, CoinGecko fallback) and calculates any feature a teammate's API did not return.
4. Anything still unavailable is passed as missing — LightGBM's native missing-value handling still produces a prediction, and the response includes a `warning`.
5. Returns the prediction plus where each feature came from (`feature_sources`).

So the service keeps working even if every teammate's API is down.

## Run locally

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
# open http://127.0.0.1:8000/docs
```

The model files `models/mri_lightgbm.txt` and `models/model_metadata.json` are produced by the notebook
[`notebooks/market_risk_index_experiment.ipynb`](../notebooks/market_risk_index_experiment.ipynb).

## Team project links

- Shared experiments repository: https://github.com/Muthu2125/36120-26SP-AT3-Group42-experiments
- Shared Streamlit repository: https://github.com/Muthu2125/36120-26SP-AT3-Group42-streamlit
- Live Streamlit app: https://36120-26sp-at3-group42-app-txebpekafswgecaurpyxi3.streamlit.app/

## Deployment on Render

Live at **https://at3-studentb-mri-api.onrender.com** (Python 3, free instance).

- **Build command:** `pip install -r requirements.txt`
- **Start command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`

Environment variables:

| Key | Value |
|---|---|
| `PYTHON_VERSION` | `3.12.13` |
| `STUDENT_A_URL` | https://student-a-asset-performance-api.onrender.com |
| `STUDENT_C_URL` | https://crypto-trend-category-api.onrender.com |
| `STUDENT_D_URL` | https://three6120-26sp-at3-group42-studentd-api.onrender.com |
| `PEER_TIMEOUT_SECONDS` | `60` (time to wait for a teammate's API, as free instances can take ~50 s to wake up) |

## Structure

```
app/
  main.py          # FastAPI app and endpoints
  features.py      # feature formulas + MRI target (shared with the notebook)
  data_source.py   # Kraken / CoinGecko data download
models/
  mri_lightgbm.txt
  model_metadata.json
requirements.txt
pyproject.toml
render.yaml
README.md
```
