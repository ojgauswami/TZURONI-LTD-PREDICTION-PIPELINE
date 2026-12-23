"""OHLCV price ingestion via yfinance with UTC bar-close alignment and fallback."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import ALL_TICKERS, SNAPSHOT_DIR, PipelineConfig

logger = logging.getLogger(__name__)

PRICES_SNAPSHOT_PATH = SNAPSHOT_DIR / "prices_snapshot.parquet"

# Approximate daily cash equity close in UTC:
# HKEX closes 16:00 HKT (UTC+8) -> 08:00 UTC
# KRX  closes 15:30 KST (UTC+9) -> 06:30 UTC
EXCHANGE_CLOSE_UTC = {
    "HKEX": (8, 0),
    "KRX": (6, 30),
}


def _normalize_bar_close_utc(date_val: pd.Timestamp, exchange: str) -> pd.Timestamp:
    ts = pd.Timestamp(date_val)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC")
    else:
        ts = ts.tz_localize("UTC")
    hh, mm = EXCHANGE_CLOSE_UTC.get(exchange, (8, 0))
    return ts.normalize() + pd.Timedelta(hours=hh, minutes=mm)


def generate_fallback_prices_snapshot(
    days: int = 35,
    end_utc: datetime | None = None,
    seed: int = 77,
) -> pd.DataFrame:
    """Generate realistic daily OHLCV bars for offline/CI runs."""
    rng = np.random.default_rng(seed)
    end_dt = (end_utc or datetime.now(timezone.utc)).date()

    base_prices = {
        "0700.HK": 412.0,
        "9988.HK": 88.5,
        "3690.HK": 162.0,
        "1211.HK": 274.0,
        "0005.HK": 74.2,
        "005930.KS": 56400.0,
        "000660.KS": 184500.0,
        "035420.KS": 196000.0,
        "035720.KS": 41200.0,
        "005380.KS": 218000.0,
    }

    rows: List[Dict[str, Any]] = []
    bdates = pd.bdate_range(end=end_dt, periods=days)
    for spec in ALL_TICKERS:
        price = base_prices.get(spec.ticker, 100.0)
        for dt in bdates:
            ret = float(rng.normal(0.001, 0.016))
            open_p = price * (1.0 + float(rng.normal(0.0, 0.004)))
            close_p = max(0.01, price * (1.0 + ret))
            high_p = max(open_p, close_p) * (1.0 + abs(float(rng.normal(0.0, 0.007))))
            low_p = min(open_p, close_p) * (1.0 - abs(float(rng.normal(0.0, 0.007))))
            vol = int(rng.integers(1_200_000, 18_000_000))
            bar_close = _normalize_bar_close_utc(dt, spec.exchange)
            rows.append(
                {
                    "ticker": spec.ticker,
                    "asset_name": spec.asset_name,
                    "exchange": spec.exchange,
                    "bar_close_utc": bar_close,
                    "open": round(open_p, 2),
                    "high": round(high_p, 2),
                    "low": round(low_p, 2),
                    "close": round(close_p, 2),
                    "volume": vol,
                    "is_fallback": True,
                }
            )
            price = close_p

    df = pd.DataFrame(rows)
    df["bar_close_utc"] = pd.to_datetime(df["bar_close_utc"], utc=True)
    return df.sort_values(["ticker", "bar_close_utc"]).reset_index(drop=True)


def ingest_yfinance_prices(
    config: PipelineConfig,
    history_days: int = 45,
    save_snapshot: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Download daily OHLCV bars from yfinance, normalized to UTC bar close."""
    meta: Dict[str, Any] = {"mode": "yfinance_live", "errors": []}
    rows: List[Dict[str, Any]] = []

    try:
        import yfinance as yf  # type: ignore

        start_dt = (datetime.now(timezone.utc) - timedelta(days=history_days)).strftime("%Y-%m-%d")
        for spec in ALL_TICKERS:
            hist = yf.download(
                spec.ticker,
                start=start_dt,
                interval="1d",
                progress=False,
                auto_adjust=True,
                threads=False,
            )
            if hist is None or hist.empty:
                meta["errors"].append(f"Empty yfinance history for {spec.ticker}")
                continue
            if isinstance(hist.columns, pd.MultiIndex):
                hist.columns = [c[0] for c in hist.columns]
            for idx, row in hist.iterrows():
                if pd.isna(row.get("Close")) or float(row["Close"]) <= 0:
                    continue
                bar_close = _normalize_bar_close_utc(pd.Timestamp(idx), spec.exchange)
                rows.append(
                    {
                        "ticker": spec.ticker,
                        "asset_name": spec.asset_name,
                        "exchange": spec.exchange,
                        "bar_close_utc": bar_close,
                        "open": float(row["Open"]) if pd.notna(row.get("Open")) else float(row["Close"]),
                        "high": float(row["High"]) if pd.notna(row.get("High")) else float(row["Close"]),
                        "low": float(row["Low"]) if pd.notna(row.get("Low")) else float(row["Close"]),
                        "close": float(row["Close"]),
                        "volume": int(row["Volume"]) if pd.notna(row.get("Volume")) else 0,
                        "is_fallback": False,
                    }
                )

        if rows:
            df = pd.DataFrame(rows)
            df["bar_close_utc"] = pd.to_datetime(df["bar_close_utc"], utc=True)
            fetched_tickers = set(df["ticker"].unique())
            missing_tickers = [t.ticker for t in ALL_TICKERS if t.ticker not in fetched_tickers]
            if missing_tickers:
                meta["errors"].append(f"Backfilled missing yfinance tickers from fallback: {missing_tickers}")
                fallback_df = (
                    pd.read_parquet(PRICES_SNAPSHOT_PATH)
                    if PRICES_SNAPSHOT_PATH.exists()
                    else generate_fallback_prices_snapshot(days=35)
                )
                fallback_df["bar_close_utc"] = pd.to_datetime(fallback_df["bar_close_utc"], utc=True)
                df = pd.concat(
                    [df, fallback_df[fallback_df["ticker"].isin(missing_tickers)]],
                    ignore_index=True,
                )
                meta["mode"] = "yfinance_live_partial_fallback"

            df = df.sort_values(["ticker", "bar_close_utc"]).reset_index(drop=True)
            if save_snapshot:
                PRICES_SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
                df.to_parquet(PRICES_SNAPSHOT_PATH, index=False)
            return df, meta
        meta["errors"].append("Insufficient yfinance rows; falling back to snapshot.")
    except Exception as exc:
        logger.warning("yfinance ingestion failed, falling back to snapshot: %s", exc)
        meta["errors"].append(str(exc))

    if not config.use_snapshot_fallback:
        raise RuntimeError("yfinance ingestion failed and USE_SNAPSHOT_FALLBACK is false.")

    if PRICES_SNAPSHOT_PATH.exists():
        df = pd.read_parquet(PRICES_SNAPSHOT_PATH)
        df["bar_close_utc"] = pd.to_datetime(df["bar_close_utc"], utc=True)
        meta["mode"] = "cached_snapshot"
    else:
        df = generate_fallback_prices_snapshot(days=35)
        if save_snapshot:
            PRICES_SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(PRICES_SNAPSHOT_PATH, index=False)
        meta["mode"] = "generated_snapshot"

    return df, meta
