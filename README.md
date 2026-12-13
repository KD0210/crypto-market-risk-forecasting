# Crypto Market Risk Forecasting (LightGBM + FastAPI)

Forecasts how risky a cryptocurrency will be **7 days ahead**, on a 0–100 **Market Risk Index (MRI)**, and serves the forecast through a **live REST API** used by a team Streamlit dashboard.

> Part of a four-person team project, *Cryptocurrency Financial Intelligence Platform* (UTS 36120 Advanced Machine Learning Application, Spring 2026, graded High Distinction).
> **This repository contains my component:** the Market Risk Index model and API.

![BTC Market Risk Index vs price](images/btc_mri_vs_price.png)

---

## Problem

Crypto prices can swing sharply within days, so looking at price alone doesn't tell investors whether risk is building or easing.
The MRI combines four risk signals into one score (0 = calm, 100 = extreme):

```
MRI = 100 × (0.40 × Volatility + 0.30 × Drawdown + 0.20 × Downside return + 0.10 × Gap risk)
```

**Goal:** predict next week's MRI so users can adjust position size or stop-losses *before* risk changes.

## What I built

| Area | Work |
|---|---|
| **Data preparation** | Combined 11 years (2014–2025) of daily CoinMarketCap data for 8 coins (BTC, ETH, XRP, SOL, DOGE, XMR, XLM, TRX). Removed 1,148 duplicate days from overlapping yearly files, checked for gaps and invalid values, and ended with **28,568 rows**. |
| **Feature engineering** | Built my own features (MA5, MA20, TrendStrength) plus rebuilt teammates' features (returns, volatility, drawdown, gap risk, relative volume) so the model could be trained on all of them. All 8 features are scale-free, so **one model works for every coin**. |
| **Leakage-safe validation** | Chronological train / validation / test split with a **7-day gap** between sets. |
| **Modelling** | LightGBM regressor compared against a training-mean baseline and a persistence baseline ("risk next week = risk today"). **Optuna** tuning (60 trials, TPE, 9 hyperparameters). |
| **Deployment** | FastAPI service on **Render** with `/health`, `/features`, `/predict` and `/model-metadata` endpoints. It pulls features live from teammates' APIs and **recalculates anything missing itself**, so it keeps working even if every other service is down. |
| **Dashboard** | MRI page in the team's Streamlit app. |

## Results (unseen test period, Apr 2024 – Dec 2025)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Mean of training set | 15.60 | 17.77 | −0.63 |
| Persistence baseline | 7.36 | 10.10 | 0.48 |
| LightGBM (default) | 8.42 | 10.53 | 0.43 |
| **LightGBM (Optuna-tuned)** | **7.21** | **9.11** | **0.57** |

- **~10% lower RMSE** than the strong persistence baseline (risk is highly persistent: day-to-day autocorrelation 0.96).
- Forecast lands in the **correct risk band 63%** of the time; nearly all misses fall in the neighbouring band.
- Errors lean cautious (over-stating risk more than under-stating it). It still missed 17 of 135 high-risk days, so it should **support, not replace**, judgement.
- Works best on volatile coins (DOGE, ETH, SOL, XLM, XRP), and less well on calmer BTC and TRX.

![Actual vs predicted MRI](images/actual_vs_predicted.png)

![Feature importance](images/feature_importance.png)

Today's MRI drives about half of the prediction, followed by MaxDrawdown, TrendStrength and Volatility20. In other words, the model mainly learns how current risk *evolves*, for example that very high risk usually cools down within a week.

## Tech stack

Python · pandas · NumPy · LightGBM · Optuna · scikit-learn · Matplotlib · FastAPI · Uvicorn · httpx · Render · Streamlit · Kraken & CoinGecko APIs

## Repository structure

```
notebooks/
  market_risk_index_experiment.ipynb   # EDA, feature engineering, feature selection, tuning, evaluation
api/
  app/main.py          # FastAPI endpoints
  app/features.py      # feature formulas + MRI target (shared with the notebook)
  app/data_source.py   # live Kraken data with CoinGecko fallback
  models/              # trained LightGBM model + metadata
  render.yaml          # Render deployment config
images/                # charts used in this README
```

## Run the API locally

```bash
cd api
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
# open http://127.0.0.1:8000/docs
```

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"token": "BTC", "forecast_horizon": 7}'
```

Live deployment: <https://at3-studentb-mri-api.onrender.com/docs>. It's a free instance, so the first request can take about a minute to wake it up. More detail is in [api/README.md](api/README.md).

## Data

The training data (CoinMarketCap daily OHLCV, 2014–2025) was provided by the course and isn't redistributed here. To re-run the notebook, place the yearly CSV files in `data/raw/<Coin (SYMBOL)>/`. The deployed API doesn't need it, because it downloads live data from the Kraken public API.

## Team and credits

Team project, Group 42. Each member built one model and API:

- **Asset Performance Index** (XGBoost): Mohammed Yaser Uddin, [repo](https://github.com/yaseruddinmohammed1-cmd/aml-at3-student-a-asset-performance)
- **Market Risk Index** (LightGBM): **Kanishk Duggal**, *this repo*
- **Trend Category** (XGBoost classifier): Yogesh Sajith Kumar, [repo](https://github.com/yogeshs3518/36120-at3-student-c-api)
- **Trading Opportunity Rating** (classifier): Muthu Kumaran Chandrasekar Jayanthi
- Shared Streamlit app: [repo](https://github.com/Muthu2125/36120-26SP-AT3-Group42-streamlit)

## Limitations

The MRI is built only from past prices, so news-driven shocks (regulation, hacks, macro events) can't be anticipated. This is an analysis tool, not investment advice.
