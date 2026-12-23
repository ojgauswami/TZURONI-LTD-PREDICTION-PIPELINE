"""End-to-end pipeline orchestrator for ingestion, UTC alignment, modeling, and reporting."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict

from src.align_features import align_and_extract_features
from src.config import ARTIFACTS_DIR, SNAPSHOT_DIR, PipelineConfig, ensure_directories
from src.ingest_apify import ingest_apify_social
from src.ingest_exa import ingest_exa_news
from src.ingest_prices import ingest_yfinance_prices
from src.model_n_plus_1 import train_and_evaluate_n_plus_1
from src.report_generator import generate_reports, sort_ticker_summary

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def run_pipeline(config: PipelineConfig | None = None) -> Dict[str, Any]:
    """Execute full sentiment + n+1 price prediction pipeline and persist artifacts."""
    ensure_directories()
    cfg = config or PipelineConfig()

    logger.info("Starting ingestion (lookback=%d days)...", cfg.lookback_days)
    social_df, apify_meta = ingest_apify_social(cfg, save_snapshot=True)
    news_df, exa_meta = ingest_exa_news(cfg, save_snapshot=True)
    prices_df, prices_meta = ingest_yfinance_prices(cfg, save_snapshot=True)

    logger.info("Aligning features with strict UTC bar-close cutoffs...")
    panel_df, summary_df, cutoff_audit = align_and_extract_features(
        prices_df=prices_df,
        social_df=social_df,
        news_df=news_df,
        lookback_days=cfg.lookback_days,
    )
    sorted_summary_df = sort_ticker_summary(summary_df)

    logger.info("Training & evaluating chronological n+1 model...")
    oos_preds_df, latest_forecasts_df, metrics_summary = train_and_evaluate_n_plus_1(panel_df)

    # Merge forecast columns into summary snapshot for fast Streamlit loading
    if not latest_forecasts_df.empty:
        sorted_summary_df = sorted_summary_df.merge(
            latest_forecasts_df[["ticker", "predicted_n_plus_1_return", "predicted_n_plus_1_price"]],
            on="ticker",
            how="left",
        )

    # Persist snapshots for Streamlit cold-start
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    sorted_summary_df.to_parquet(SNAPSHOT_DIR / "latest_summary.parquet", index=False)
    panel_df.to_parquet(SNAPSHOT_DIR / "panel.parquet", index=False)
    if not oos_preds_df.empty:
        oos_preds_df.to_parquet(SNAPSHOT_DIR / "oos_predictions.parquet", index=False)
    if not latest_forecasts_df.empty:
        latest_forecasts_df.to_parquet(SNAPSHOT_DIR / "latest_forecasts.parquet", index=False)

    manifest: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "lookback_days": cfg.lookback_days,
        "tickers_count": int(sorted_summary_df["ticker"].nunique()),
        "utc_ranges": {
            "prices_min_utc": prices_df["bar_close_utc"].min().isoformat() if not prices_df.empty else None,
            "prices_max_utc": prices_df["bar_close_utc"].max().isoformat() if not prices_df.empty else None,
            "social_min_utc": social_df["published_at_utc"].min().isoformat() if not social_df.empty else None,
            "social_max_utc": social_df["published_at_utc"].max().isoformat() if not social_df.empty else None,
            "news_min_utc": news_df["published_at_utc"].min().isoformat() if not news_df.empty else None,
            "news_max_utc": news_df["published_at_utc"].max().isoformat() if not news_df.empty else None,
        },
        "row_counts": {
            "prices": int(len(prices_df)),
            "social": int(len(social_df)),
            "news": int(len(news_df)),
            "panel": int(len(panel_df)),
            "oos_test": int(len(oos_preds_df)),
        },
        "ingestion": {
            "apify": apify_meta,
            "exa": exa_meta,
            "prices": prices_meta,
        },
        "cutoff_audit": cutoff_audit,
        "validation_metrics": metrics_summary,
    }

    report_paths = generate_reports(
        summary_df=sorted_summary_df,
        latest_forecasts_df=latest_forecasts_df,
        metrics_summary=metrics_summary,
        manifest=manifest,
    )
    manifest["reports"] = report_paths

    manifest_path = ARTIFACTS_DIR / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Pipeline complete. Manifest written to %s", manifest_path)
    return manifest


if __name__ == "__main__":
    run_pipeline()
