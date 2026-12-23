"""Streamlit live dashboard for TZURONI LTD. / CrowdWisdomTrading assignment."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import ARTIFACTS_DIR, ASSETS_DIR, SNAPSHOT_DIR, PipelineConfig
from src.pipeline import run_pipeline

st.set_page_config(
    page_title="TZURONI / CrowdWisdomTrading — Sentiment & n+1 Forecast",
    page_icon="📈",
    layout="wide",
)


def _load_artifacts():
    summary_path = SNAPSHOT_DIR / "latest_summary.parquet"
    manifest_path = ARTIFACTS_DIR / "run_manifest.json"
    oos_path = SNAPSHOT_DIR / "oos_predictions.parquet"

    if not summary_path.exists() or not manifest_path.exists():
        run_pipeline()

    summary_df = pd.read_parquet(summary_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    oos_df = pd.read_parquet(oos_path) if oos_path.exists() else pd.DataFrame()
    return summary_df, manifest, oos_df


def main() -> None:
    st.title("📈 TZURONI LTD. / CrowdWisdomTrading — Sentiment & n+1 Price Prediction")
    st.caption(
        "Multi-market (HKEX & KRX) social + news sentiment pipeline with strict UTC cutoff alignment "
        "and chronological n+1 validation."
    )

    with st.sidebar:
        st.header("Runtime & Live Refresh")
        st.markdown(
            "Default mode loads committed snapshot artifacts for instant, free-tier-safe cold starts. "
            "Provide your own tokens below to run a live refresh."
        )
        apify_token = st.text_input("Apify Token (optional)", type="password")
        exa_key = st.text_input("Exa API Key (optional)", type="password")
        lookback = st.slider("Lookback Window (days)", min_value=5, max_value=20, value=10)

        if st.button("🔄 Run Pipeline Refresh", use_container_width=True):
            with st.spinner("Running ingestion, UTC alignment, and n+1 validation..."):
                cfg = PipelineConfig(
                    lookback_days=lookback,
                    apify_token=apify_token.strip(),
                    exa_api_key=exa_key.strip(),
                    use_snapshot_fallback=True,
                )
                run_pipeline(cfg)
            st.success("Refresh complete!")

    summary_df, manifest, oos_df = _load_artifacts()

    # Data Source Status Banner
    ing = manifest.get("ingestion", {})
    apify_mode = ing.get("apify", {}).get("mode", "unknown")
    exa_mode = ing.get("exa", {}).get("mode", "unknown")
    prices_mode = ing.get("prices", {}).get("mode", "unknown")
    st.info(
        f"**Last Run (UTC):** `{manifest.get('generated_at_utc', 'N/A')}`  |  "
        f"**Social (Apify):** `{apify_mode}`  |  "
        f"**News (Exa):** `{exa_mode}`  |  "
        f"**Prices (yfinance):** `{prices_mode}`"
    )

    # KPI Row
    metrics = manifest.get("validation_metrics", {})
    m = metrics.get("model", {})
    b = metrics.get("naive_baseline", {})
    audit = manifest.get("cutoff_audit", {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tracked Tickers", manifest.get("tickers_count", len(summary_df)))
    c2.metric("Ridge Dir. Accuracy", f"{m.get('directional_accuracy', 0.0)*100:.1f}%")
    c3.metric("Naive Baseline Dir. Acc.", f"{b.get('directional_accuracy', 0.0)*100:.1f}%")
    c4.metric("UTC Leakage Violations", audit.get("leakage_violations_detected", 0))

    st.divider()

    # Exchange Tabs
    tab_hk, tab_kr, tab_charts, tab_val, tab_audit = st.tabs(
        [
            "🇭🇰 HKEX (Hong Kong)",
            "🇰🇷 KRX (South Korea)",
            "📉 Sentiment & Disagreement Charts",
            "📊 n+1 Validation",
            "🛡️ UTC Audit & Manifest",
        ]
    )

    display_cols = [
        "ticker",
        "asset_name",
        "current_price",
        "sentiment_score",
        "engagement_weighted_sentiment",
        "direction",
        "position_signal",
        "support_level",
        "resistance_level",
        "social_mentions",
        "disagreement_index",
        "disagreement_flag",
        "predicted_n_plus_1_price",
        "predicted_n_plus_1_return",
    ]

    with tab_hk:
        hk_df = summary_df[summary_df["exchange"] == "HKEX"]
        cols = [c for c in display_cols if c in hk_df.columns]
        st.dataframe(hk_df[cols], use_container_width=True, hide_index=True)

    with tab_kr:
        kr_df = summary_df[summary_df["exchange"] == "KRX"]
        cols = [c for c in display_cols if c in kr_df.columns]
        st.dataframe(kr_df[cols], use_container_width=True, hide_index=True)

    with tab_charts:
        st.subheader("Engagement-Weighted Sentiment & Retail-vs-News Divergence")
        sent_chart = ASSETS_DIR / "sentiment_overview.png"
        dis_chart = ASSETS_DIR / "disagreement_and_signals.png"
        if sent_chart.exists():
            st.image(str(sent_chart), use_container_width=True)
        if dis_chart.exists():
            st.image(str(dis_chart), use_container_width=True)

    with tab_val:
        st.subheader("Out-of-Sample Chronological Backtest vs. Naive Persistence")
        col_a, col_b = st.columns(2)
        with col_a:
            st.json({"Ridge Model": m, "Naive Persistence": b})
        with col_b:
            val_chart = ASSETS_DIR / "n_plus_1_validation.png"
            if val_chart.exists():
                st.image(str(val_chart), use_container_width=True)
        if not oos_df.empty:
            st.dataframe(oos_df.tail(25), use_container_width=True, hide_index=True)

    with tab_audit:
        st.subheader("Leak-Free UTC Cutoff Audit")
        a1, a2, a3 = st.columns(3)
        a1.metric("Dropped After Latest Close (Social / News)", f"{audit.get('social_dropped_after_latest_close', 0)} / {audit.get('news_dropped_after_latest_close', 0)}")
        a2.metric("Shifted to Next Bar (Social / News)", f"{audit.get('social_shifted_to_next_bar', 0)} / {audit.get('news_shifted_to_next_bar', 0)}")
        a3.metric("Leakage Violations", audit.get("leakage_violations_detected", 0))
        with st.expander("Full Reproducibility Manifest (JSON)"):
            st.json(manifest)


if __name__ == "__main__":
    main()
