"""Pytest suite for TZURONI LTD. / CrowdWisdomTrading pipeline."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from src.align_features import align_and_extract_features
from src.config import ALL_TICKERS, HKEX_TICKERS, KRX_TICKERS, PipelineConfig
from src.ingest_apify import generate_fallback_social_snapshot
from src.ingest_exa import generate_fallback_news_snapshot
from src.ingest_prices import generate_fallback_prices_snapshot
from src.model_n_plus_1 import train_and_evaluate_n_plus_1
from src.pipeline import run_pipeline
from src.report_generator import sort_ticker_summary


def test_ticker_universe_and_actor_override(monkeypatch):
    assert len(HKEX_TICKERS) == 5
    assert len(KRX_TICKERS) == 5
    assert len(ALL_TICKERS) == 10

    monkeypatch.setenv("APIFY_ACTOR_IDS", '{"hk_telegram":"custom/tg-actor"}')
    cfg = PipelineConfig()
    assert cfg.apify_actor_ids["hk_telegram"] == "custom/tg-actor"
    assert "kr_naver" in cfg.apify_actor_ids


def test_leak_free_utc_cutoff_audit():
    end_utc = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
    prices = generate_fallback_prices_snapshot(days=20, end_utc=end_utc, seed=11)
    social = generate_fallback_social_snapshot(lookback_days=10, end_utc=end_utc, seed=12)
    news = generate_fallback_news_snapshot(lookback_days=10, end_utc=end_utc, seed=13)

    # Inject a post published AFTER the latest bar close for 0700.HK -> must be dropped
    latest_hk_close = prices[prices["ticker"] == "0700.HK"]["bar_close_utc"].max()
    future_post = pd.DataFrame(
        [
            {
                "ticker": "0700.HK",
                "exchange": "HKEX",
                "source_key": "hk_telegram",
                "source_name": "Telegram HK Finance",
                "source_type": "social_chat",
                "published_at_utc": latest_hk_close + pd.Timedelta(hours=3),
                "text": "Future leaked post that must be dropped",
                "engagement": 9999,
                "sentiment": 0.99,
                "is_fallback": True,
            }
        ]
    )
    social_with_future = pd.concat([social, future_post], ignore_index=True)

    panel_df, summary_df, audit = align_and_extract_features(
        prices_df=prices,
        social_df=social_with_future,
        news_df=news,
        lookback_days=10,
    )

    assert audit["social_dropped_after_latest_close"] >= 1
    assert audit["leakage_violations_detected"] == 0
    assert len(summary_df) == 10

    required_cols = {
        "ticker",
        "asset_name",
        "current_price",
        "sentiment_score",
        "direction",
        "position_signal",
        "support_level",
        "resistance_level",
        "social_mentions",
        "engagement_weighted_sentiment",
        "disagreement_index",
    }
    assert required_cols.issubset(set(summary_df.columns))
    assert not panel_df.empty


def test_sorting_and_chronological_n_plus_1():
    end_utc = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
    prices = generate_fallback_prices_snapshot(days=25, end_utc=end_utc, seed=21)
    social = generate_fallback_social_snapshot(lookback_days=10, end_utc=end_utc, seed=22)
    news = generate_fallback_news_snapshot(lookback_days=10, end_utc=end_utc, seed=23)

    panel_df, summary_df, _ = align_and_extract_features(prices, social, news, lookback_days=10)
    sorted_df = sort_ticker_summary(summary_df)

    for ex in ("HKEX", "KRX"):
        sub = sorted_df[sorted_df["exchange"] == ex]
        assert len(sub) == 5
        mentions = sub["social_mentions"].tolist()
        assert mentions == sorted(mentions, reverse=True)

    oos_df, latest_df, metrics = train_and_evaluate_n_plus_1(panel_df)
    assert not oos_df.empty
    assert len(latest_df) == 10
    assert metrics["test_samples"] == len(oos_df)
    assert "directional_accuracy" in metrics["model"]
    assert "directional_accuracy" in metrics["naive_baseline"]


def test_end_to_end_pipeline_and_app_import(tmp_path):
    cfg = PipelineConfig(apify_token="", exa_api_key="", use_snapshot_fallback=True)
    manifest = run_pipeline(cfg)

    assert manifest["tickers_count"] == 10
    assert manifest["cutoff_audit"]["leakage_violations_detected"] == 0
    assert (pd.read_parquet("data/snapshots/latest_summary.parquet")).shape[0] == 10
    assert json.loads(open("artifacts/run_manifest.json", encoding="utf-8").read())["tickers_count"] == 10

    import app  # noqa: F401
