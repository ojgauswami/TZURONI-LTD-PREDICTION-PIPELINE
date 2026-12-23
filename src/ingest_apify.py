"""Social data ingestion via Apify with configurable Actor IDs and snapshot fallback."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import (
    ALL_TICKERS,
    EXCHANGE_SOCIAL_SOURCES,
    SNAPSHOT_DIR,
    PipelineConfig,
    TickerSpec,
)
from src.sentiment import score_text_sentiment

logger = logging.getLogger(__name__)

SOCIAL_SNAPSHOT_PATH = SNAPSHOT_DIR / "social_snapshot.parquet"


def _build_actor_input(source_key: str, tickers: List[TickerSpec], since_utc: datetime) -> Dict[str, Any]:
    """Build actor-specific input payload for Apify runs."""
    queries = [kw for t in tickers for kw in t.keywords[:2]]
    if "telegram" in source_key:
        channels = (
            ["hk_stocks_chat", "hsi_traders"]
            if source_key.startswith("hk")
            else ["krx_equities", "kospi_alpha"]
        )
        return {
            "profiles": channels,
            "postsFrom": since_utc.strftime("%Y-%m-%d"),
            "maxPosts": 40,
        }
    if source_key == "kr_naver":
        urls = [
            {"url": f"https://finance.naver.com/item/board.naver?code={t.ticker.split('.')[0]}"}
            for t in tickers
        ]
    else:
        # hk_forum (LIHKG / AAStocks)
        urls = [
            {"url": f"https://www.aastocks.com/en/stocks/quote/detail-quote.aspx?symbol={t.ticker.split('.')[0]}"}
            for t in tickers
        ]
    return {
        "startUrls": urls,
        "maxRequestsPerCrawl": 10,
        "pageFunction": (
            "async function pageFunction(context) { "
            "const { $, request } = context; "
            "const title = $('title').text().trim(); "
            "const text = $('body').text().replace(/\\s+/g, ' ').trim().slice(0, 1200); "
            "return { url: request.url, title, text, date: new Date().toISOString() }; "
            "}"
        ),
    }


def _normalize_apify_items(
    items: List[Dict[str, Any]],
    source_meta: Dict[str, str],
    exchange: str,
    tickers: List[TickerSpec],
) -> List[Dict[str, Any]]:
    """Map raw Apify dataset items into unified UTC-normalized schema."""
    rows: List[Dict[str, Any]] = []
    for item in items:
        text = str(
            item.get("text")
            or item.get("message")
            or item.get("title")
            or item.get("content")
            or ""
        ).strip()
        if not text:
            continue

        matched_ticker = None
        lower_text = text.lower()
        for t in tickers:
            if any(kw.lower() in lower_text for kw in t.keywords):
                matched_ticker = t.ticker
                break
        if matched_ticker is None:
            continue

        raw_ts = item.get("date") or item.get("timestamp") or item.get("createdAt")
        ts = pd.to_datetime(raw_ts, utc=True, errors="coerce")
        if pd.isna(ts):
            ts = pd.Timestamp.now(tz="UTC")

        likes = int(item.get("likes", item.get("upvotes", 0)) or 0)
        replies = int(item.get("replies", item.get("comments", 0)) or 0)
        reposts = int(item.get("forwards", item.get("shares", 0)) or 0)
        views = int(item.get("views", item.get("viewCount", 0)) or 0)
        author_followers = int(item.get("authorFollowers", item.get("followers", 0)) or 0)
        engagement = max(
            1,
            int(1 + likes + 2 * replies + 3 * reposts + 0.05 * views + 0.01 * author_followers),
        )

        rows.append(
            {
                "ticker": matched_ticker,
                "exchange": exchange,
                "source_key": source_meta["source_key"],
                "source_name": source_meta["source_name"],
                "source_type": source_meta["source_type"],
                "published_at_utc": ts.isoformat(),
                "text": text[:500],
                "likes": likes,
                "reposts": reposts,
                "views": views,
                "author_followers": author_followers,
                "engagement": engagement,
                "sentiment": score_text_sentiment(text),
                "is_fallback": False,
            }
        )
    return rows


def generate_fallback_social_snapshot(
    lookback_days: int = 10,
    end_utc: datetime | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Create deterministic, realistic multi-source social posts for offline/CI runs."""
    rng = np.random.default_rng(seed)
    end_dt = end_utc or datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)

    bullish_templates = [
        "{name} ({ticker}) showing strong institutional accumulation and breakout volume above support.",
        "Bullish momentum on {name}: margin expansion and upbeat guidance keep buyers active.",
        "Traders watching {ticker} rally after upbeat sector demand and buyback chatter.",
    ]
    bearish_templates = [
        "{name} ({ticker}) facing near-term headwind and profit-taking near resistance.",
        "Bearish divergence on {ticker} as retail sentiment turns cautious ahead of macro data.",
        "Selling pressure on {name}: valuation multiple compression and weak volume.",
    ]
    neutral_templates = [
        "{name} ({ticker}) consolidating sideways in a tight range; waiting for catalyst.",
        "Mixed chatter on {ticker} today with balanced bids and asks.",
    ]

    # Slight ticker-specific sentiment bias for realistic cross-sectional sorting
    ticker_bias = {
        "0700.HK": 0.62,
        "9988.HK": 0.56,
        "3690.HK": 0.44,
        "1211.HK": 0.66,
        "0005.HK": 0.51,
        "005930.KS": 0.58,
        "000660.KS": 0.68,
        "035420.KS": 0.47,
        "035720.KS": 0.38,
        "005380.KS": 0.55,
    }

    rows: List[Dict[str, Any]] = []
    for spec in ALL_TICKERS:
        sources = EXCHANGE_SOCIAL_SOURCES[spec.exchange]
        bias = ticker_bias.get(spec.ticker, 0.5)
        for day_offset in range(lookback_days):
            day_base = end_dt - timedelta(days=lookback_days - 1 - day_offset)
            for src in sources:
                n_posts = int(rng.integers(3, 8))
                for _ in range(n_posts):
                    # Spread posts across market and off-market UTC hours
                    hour = int(rng.integers(0, 24))
                    minute = int(rng.integers(0, 60))
                    pub_ts = day_base.replace(hour=hour, minute=minute, second=0, microsecond=0)

                    roll = float(rng.random())
                    if roll < bias - 0.12:
                        tpl = bullish_templates[int(rng.integers(0, len(bullish_templates)))]
                    elif roll > bias + 0.18:
                        tpl = bearish_templates[int(rng.integers(0, len(bearish_templates)))]
                    else:
                        tpl = neutral_templates[int(rng.integers(0, len(neutral_templates)))]

                    text = tpl.format(name=spec.asset_name, ticker=spec.ticker)
                    engagement = int(rng.integers(5, 180))
                    rows.append(
                        {
                            "ticker": spec.ticker,
                            "exchange": spec.exchange,
                            "source_key": src["source_key"],
                            "source_name": src["source_name"],
                            "source_type": src["source_type"],
                            "published_at_utc": pub_ts.isoformat(),
                            "text": text,
                            "engagement": engagement,
                            "sentiment": score_text_sentiment(text),
                            "is_fallback": True,
                        }
                    )

    df = pd.DataFrame(rows)
    df["published_at_utc"] = pd.to_datetime(df["published_at_utc"], utc=True)
    return df.sort_values("published_at_utc").reset_index(drop=True)


def ingest_apify_social(
    config: PipelineConfig,
    save_snapshot: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Fetch social posts via Apify or fall back to cached/generated snapshot."""
    since_utc = datetime.now(timezone.utc) - timedelta(days=config.lookback_days)
    meta: Dict[str, Any] = {
        "mode": "snapshot_fallback",
        "actors_used": {},
        "errors": [],
    }

    if config.apify_token:
        try:
            from apify_client import ApifyClient  # type: ignore

            client = ApifyClient(config.apify_token)
            all_rows: List[Dict[str, Any]] = []
            for exchange, sources in EXCHANGE_SOCIAL_SOURCES.items():
                ex_tickers = [t for t in ALL_TICKERS if t.exchange == exchange]
                for src in sources:
                    s_key = src["source_key"]
                    actor_id = config.apify_actor_ids.get(s_key)
                    if not actor_id:
                        continue
                    meta["actors_used"][s_key] = actor_id
                    try:
                        run_input = _build_actor_input(s_key, ex_tickers, since_utc)
                        run = client.actor(actor_id).call(
                            run_input=run_input,
                            run_timeout=timedelta(seconds=60),
                            max_items=50,
                        )
                        dataset_id = getattr(run, "default_dataset_id", None) or (
                            run.get("defaultDatasetId") if isinstance(run, dict) else None
                        )
                        if dataset_id:
                            items = list(client.dataset(dataset_id).iterate_items())
                            all_rows.extend(_normalize_apify_items(items, src, exchange, ex_tickers))
                    except Exception as actor_exc:
                        logger.warning("Apify actor %s (%s) failed: %s", s_key, actor_id, actor_exc)
                        meta["errors"].append(f"{s_key} ({actor_id}): {actor_exc}")

            if all_rows:
                df = pd.DataFrame(all_rows)
                df["published_at_utc"] = pd.to_datetime(df["published_at_utc"], utc=True)
                meta["mode"] = "live_apify"
                if save_snapshot:
                    SOCIAL_SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
                    df.to_parquet(SOCIAL_SNAPSHOT_PATH, index=False)
                return df, meta
            meta["errors"].append("Live Apify run returned 0 matched items; using fallback.")
        except Exception as exc:
            logger.warning("Apify live ingestion failed, falling back to snapshot: %s", exc)
            meta["errors"].append(str(exc))

    if not config.use_snapshot_fallback and not config.apify_token:
        raise RuntimeError("APIFY_TOKEN is missing and USE_SNAPSHOT_FALLBACK is false.")

    if SOCIAL_SNAPSHOT_PATH.exists():
        df = pd.read_parquet(SOCIAL_SNAPSHOT_PATH)
        df["published_at_utc"] = pd.to_datetime(df["published_at_utc"], utc=True)
        meta["mode"] = "cached_snapshot"
    else:
        df = generate_fallback_social_snapshot(lookback_days=config.lookback_days)
        if save_snapshot:
            SOCIAL_SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(SOCIAL_SNAPSHOT_PATH, index=False)
        meta["mode"] = "generated_snapshot"

    meta["actors_used"] = {
        k: config.apify_actor_ids.get(k, "")
        for sources in EXCHANGE_SOCIAL_SOURCES.values()
        for k in [s["source_key"] for s in sources]
    }
    return df, meta
