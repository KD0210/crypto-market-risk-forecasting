"""Feature engineering and Market Risk Index (MRI) target for Student B.

Every formula follows the AT3 brief. All rolling windows only look backwards
(today and earlier), so nothing here leaks future information.

The same code is used in the experimentation notebook and in the deployed API,
so the model sees identical features in training and in production.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Who owns which feature (from the brief)
# ---------------------------------------------------------------------------
FEATURE_OWNERS = {
    "DailyReturn": "A",
    "Return5": "A",
    "Return20": "A",
    "Momentum": "A",
    "MA5": "B",
    "MA20": "B",
    "TrendStrength": "B",
    "Volatility20": "C",
    "MaxPrice20": "C",
    "MaxDrawdown": "C",
    "GapRisk": "C",
    "SMA20Volume": "D",
    "RelativeVolume": "D",
}
OWN_FEATURES = ["MA5", "MA20", "TrendStrength"]

# Features the MRI model is trained on. All are scale-free (ratios), so one
# model works for every coin regardless of its price level.
#  - Return20, Volatility20, MaxDrawdown (from MaxPrice20), GapRisk -> required by the brief
#  - TrendStrength (mine), Return5 (A), RelativeVolume (D) -> extra context
#  - MRI_t -> today's risk index, computed from the required features
MODEL_FEATURES = [
    "Return20",
    "Volatility20",
    "MaxDrawdown",
    "GapRisk",
    "TrendStrength",
    "Return5",
    "RelativeVolume",
    "MRI_t",
]

HORIZON = 7


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add every engineered feature from the brief.

    `df` must hold one coin, sorted by date, with columns
    open, high, low, close, volume.
    """
    out = df.copy()
    c, o, h, v = out["close"], out["open"], out["high"], out["volume"]
    prev_c = c.shift(1)

    # Student A
    out["DailyReturn"] = c.pct_change(1)
    out["Return5"] = c.pct_change(5)
    out["Return20"] = c.pct_change(20)
    out["Momentum"] = c - c.shift(20)
    # Student B (mine)
    out["MA5"] = c.rolling(5).mean()
    out["MA20"] = c.rolling(20).mean()
    out["TrendStrength"] = out["MA5"] / out["MA20"] - 1
    # Student C
    out["Volatility20"] = out["DailyReturn"].rolling(20).std()
    out["MaxPrice20"] = h.rolling(20).max()
    out["MaxDrawdown"] = (out["MaxPrice20"] - c) / out["MaxPrice20"]
    out["GapRisk"] = ((o - prev_c).abs() / prev_c).rolling(20).mean()
    # Student D
    out["SMA20Volume"] = v.rolling(20).mean()
    out["RelativeVolume"] = v / out["SMA20Volume"]

    out["MRI_t"] = mri_from_features(
        out["Volatility20"], out["MaxDrawdown"], out["Return20"], out["GapRisk"]
    )
    return out.replace([np.inf, -np.inf], np.nan)


def mri_from_features(vol20, drawdown, return20, gap_risk):
    """Market Risk Index (0-100) exactly as defined in the brief."""
    vrn = np.minimum(vol20 / 0.10, 1)
    drn = np.minimum(drawdown / 0.40, 1)
    rr = np.abs(np.minimum(return20, 0))
    rrn = np.minimum(rr / 0.30, 1)
    grn = np.minimum(gap_risk / 0.10, 1)
    return 100 * (0.40 * vrn + 0.30 * drn + 0.20 * rrn + 0.10 * grn)


def add_target(df: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """Target = MRI 7 days ahead (t+7). Rows with no future value get NaN."""
    out = df.copy()
    out["MRI_target"] = out["MRI_t"].shift(-horizon)
    return out


def risk_level(mri: float) -> str:
    """Plain-language band for the Streamlit page."""
    if mri is None or (isinstance(mri, float) and np.isnan(mri)):
        return "Unknown"
    if mri < 20:
        return "Low"
    if mri < 40:
        return "Moderate"
    if mri < 60:
        return "Elevated"
    if mri < 80:
        return "High"
    return "Extreme"
