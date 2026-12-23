"""News ingestion via Exa.com (`exa-py`) with UTC normalization and snapshot fallback."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import ALL_TICKERS, SNAPSHOT_DIR, PipelineConfig
from src.sentiment import score_text_sentiment

logger = logging.getLogger(__name__)

NEWS_SNAPSHOT_PATH = SNAPSHOT_DIR / "news_snapshot.parquet"


def generate_fallback_news_snapshot(
    lookback_days: int = 10,
    end_utc: datetime | None = None,
    seed: int = 108,
) -> pd.DataFrame:
    """Create deterministic, realistic financial news highlights for offline/CI runs."""
    rng = np.random.default_rng(seed)
    end_dt = end_utc or datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)

    positive_headlines = [
        "{name} beats quarterly margin estimates as AI and cloud demand accelerate",
        "Analysts upgrade {name} ({ticker}) citing resilient free cash flow and buybacks",
        "{name} expands regional market share with new strategic partnership",
    ]
    negative_headlines = [
        "{name} faces regulatory scrutiny and softer export orders, analysts trim targets",
        "Margin headwinds weigh on {name} ({ticker}) amid heightened price competition",
        "{name} downgraded to neutral on near-term supply chain uncertainty",
    ]
    neutral_headlines = [
        "{name} ({ticker}) schedules investor day ahead of quarterly earnings release",
        "Sector rotation keeps {name} trading within established technical range",
    ]

    news_bias = {
        "0700.HK": 0.65,
        "9988.HK": 0.50,
        "3690.HK": 0.42,
        "1211.HK": 0.60,
        "0005.HK": 0.55,
        "005930.KS": 0.48,  # Intentionally slightly divergent from retail social for disagreement index demo
        "000660.KS": 0.70,
        "035420.KS": 0.52,
        "035720.KS": 0.35,
        "005380.KS": 0.58,
    }

    rows: List[Dict[str, Any]] = []
    for spec in ALL_TICKERS:
        bias = news_bias.get(spec.ticker, 0.5)
        for day_offset in range(lookback_days):
            day_base = end_dt - timedelta(days=lookback_days - 1 - day_offset)
            n_articles = int(rng.integers(1, 4))
            for idx in range(n_articles):
                pub_ts = day_base.replace(hour=int(rng.integers(1, 22)), minute=int(rng.integers(0, 60)))
                roll = float(rng.random())
                if roll < bias - 0.10:
                    title = positive_headlines[int(rng.integers(0, len(positive_headlines)))]
                elif roll > bias + 0.15:
                    title = negative_headlines[int(rng.integers(0, len(negative_headlines)))]
                else:
                    title = neutral_headlines[int(rng.integers(0, len(neutral_headlines)))]

                headline = title.format(name=spec.asset_name, ticker=spec.ticker)
                rows.append(
                    {
                        "ticker": spec.ticker,
                        "exchange": spec.exchange,
                        "source_name": "Exa Financial News",
                        "source_type": "news",
                        "published_at_utc": pub_ts.isoformat(),
                        "title": headline,
                        "highlight": headline,
                        "url": f"https://example.com/news/{spec.ticker.lower()}/{day_offset}-{idx}",
                        "sentiment": score_text_sentiment(headline),
                        "is_fallback": True,
                    }
                )

    df = pd.DataFrame(rows)
    df["published_at_utc"] = pd.to_datetime(df["published_at_utc"], utc=True)
    return df.sort_values("published_at_utc").reset_index(drop=True)


def ingest_exa_news(
    config: PipelineConfig,
    save_snapshot: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Fetch recent ticker news via Exa.com or fall back to cached/generated snapshot."""
    since_utc = datetime.now(timezone.utc) - timedelta(days=config.lookback_days)
    meta: Dict[str, Any] = {"mode": "snapshot_fallback", "errors": []}

    if config.exa_api_key:
        try:
            from exa_py import Exa  # type: ignore

            exa = Exa(api_key=config.exa_api_key)
            rows: List[Dict[str, Any]] = []
            start_iso = since_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

            for spec in ALL_TICKERS:
                query = f"{spec.asset_name} {spec.ticker} stock earnings market news"
                response = exa.search(
                    query,
                    type="auto",
                    category="news",
                    num_results=5,
                    start_published_date=start_iso,
                    contents={"highlights": {"max_characters": 400}},
                )
                for res in getattr(response, "results", []):
                    pub_raw = getattr(res, "published_date", None)
                    ts = pd.to_datetime(pub_raw, utc=True, errors="coerce")
                    if pd.isna(ts):
                        ts = pd.Timestamp.now(tz="UTC")
                    title = str(getattr(res, "title", "") or "")
                    highlights = getattr(res, "highlights", None) or []
                    highlight_text = " ".join(str(h) for h in highlights).strip() or title
                    rows.append(
                        {
                            "ticker": spec.ticker,
                            "exchange": spec.exchange,
                            "source_name": "Exa Financial News",
                            "source_type": "news",
                            "published_at_utc": ts.isoformat(),
                            "title": title[:240],
                            "highlight": highlight_text[:500],
                            "url": str(getattr(res, "url", "") or ""),
                            "sentiment": score_text_sentiment(f"{title}. {highlight_text}"),
                            "is_fallback": False,
                        }
                    )

            if rows:
                df = pd.DataFrame(rows)
                df["published_at_utc"] = pd.to_datetime(df["published_at_utc"], utc=True)
                meta["mode"] = "live_exa"
                if save_snapshot:
                    NEWS_SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
                    df.to_parquet(NEWS_SNAPSHOT_PATH, index=False)
                return df, meta
            meta["errors"].append("Live Exa search returned 0 results; using fallback.")
        except Exception as exc:
            logger.warning("Exa live ingestion failed, falling back to snapshot: %s", exc)
            meta["errors"].append(str(exc))

    if not config.use_snapshot_fallback and not config.exa_api_key:
        raise RuntimeError("EXA_API_KEY is missing and USE_SNAPSHOT_FALLBACK is false.")

    if NEWS_SNAPSHOT_PATH.exists():
        df = pd.read_parquet(NEWS_SNAPSHOT_PATH)
        df["published_at_utc"] = pd.to_datetime(df["published_at_utc"], utc=True)
        meta["mode"] = "cached_snapshot"
    else:
        df = generate_fallback_news_snapshot(lookback_days=config.lookback_days)
        if save_snapshot:
            NEWS_SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(NEWS_SNAPSHOT_PATH, index=False)
        meta["mode"] = "generated_snapshot"

    return df, meta
