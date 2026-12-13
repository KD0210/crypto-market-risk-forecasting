"""Live daily OHLCV data from public APIs.

Primary: Kraken public OHLC endpoint (no API key needed).
Fallback: CoinGecko market_chart (close + volume only; open is approximated
by the previous close, high/low by the close).
"""
from __future__ import annotations

import httpx
import pandas as pd

SUPPORTED_TOKENS = ["BTC", "ETH", "XRP", "SOL", "DOGE", "XLM", "TRX", "XMR"]

KRAKEN_PAIRS = {
    "BTC": "XBTUSD",
    "ETH": "ETHUSD",
    "XRP": "XRPUSD",
    "SOL": "SOLUSD",
    "DOGE": "XDGUSD",
    "XLM": "XLMUSD",
    "TRX": "TRXUSD",
    "XMR": "XMRUSD",
}
COINGECKO_IDS = {
    "BTC": "bitcoin",
    "ETH": "ethereum",
    "XRP": "ripple",
    "SOL": "solana",
    "DOGE": "dogecoin",
    "XLM": "stellar",
    "TRX": "tron",
    "XMR": "monero",
}

TIMEOUT = httpx.Timeout(15.0)


class DataUnavailable(Exception):
    pass


def _from_kraken(token: str) -> pd.DataFrame:
    r = httpx.get(
        "https://api.kraken.com/0/public/OHLC",
        params={"pair": KRAKEN_PAIRS[token], "interval": 1440},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    body = r.json()
    if body.get("error"):
        raise DataUnavailable(f"Kraken: {body['error']}")
    key = next(k for k in body["result"] if k != "last")
    rows = body["result"][key]
    df = pd.DataFrame(
        rows, columns=["time", "open", "high", "low", "close", "vwap", "volume", "count"]
    )
    df["date"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_localize(None).dt.normalize()
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    # Kraken volume is in coin units; convert to USD so it matches the training data
    df["volume"] = df["volume"] * df["vwap"].astype(float)
    df = df[["date", "open", "high", "low", "close", "volume"]]
    # The last candle is today's and still forming -> drop it
    return df.iloc[:-1].reset_index(drop=True)


def _from_coingecko(token: str) -> pd.DataFrame:
    r = httpx.get(
        f"https://api.coingecko.com/api/v3/coins/{COINGECKO_IDS[token]}/market_chart",
        params={"vs_currency": "usd", "days": 120, "interval": "daily"},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    body = r.json()
    px = pd.DataFrame(body["prices"], columns=["ts", "close"])
    vol = pd.DataFrame(body["total_volumes"], columns=["ts", "volume"])
    df = px.merge(vol, on="ts")
    df["date"] = pd.to_datetime(df["ts"], unit="ms").dt.normalize()
    df = df.drop_duplicates("date", keep="last").sort_values("date")
    df["open"] = df["close"].shift(1)
    df["high"] = df[["open", "close"]].max(axis=1)
    df["low"] = df[["open", "close"]].min(axis=1)
    df = df.dropna(subset=["open"])
    return df[["date", "open", "high", "low", "close", "volume"]].iloc[:-1].reset_index(drop=True)


def get_daily_ohlcv(token: str) -> tuple[pd.DataFrame, str]:
    """Return (dataframe, source_name). Raises DataUnavailable if every source fails."""
    errors = []
    for name, fn in (("kraken", _from_kraken), ("coingecko", _from_coingecko)):
        try:
            df = fn(token)
            if len(df) >= 30:
                return df, name
            errors.append(f"{name}: only {len(df)} rows")
        except Exception as exc:  # network error, bad pair, rate limit...
            errors.append(f"{name}: {exc}")
    raise DataUnavailable("; ".join(errors))
