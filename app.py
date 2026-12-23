"""Streamlit live dashboard (Apple / iOS Stocks-inspired UI) for TZURONI LTD. / CrowdWisdomTrading."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.config import ARTIFACTS_DIR, ASSETS_DIR, SNAPSHOT_DIR, PipelineConfig
from src.pipeline import run_pipeline

st.set_page_config(
    page_title="TZURONI / CrowdWisdomTrading — Market Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

IOS_CSS = """
<style>
  html, body, [class*="css"] {
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Segoe UI", Roboto, sans-serif;
  }
  .stApp {
    background-color: #000000;
    color: #F5F5F7;
  }
  .ios-hero {
    background: linear-gradient(135deg, #1C1C1E 0%, #121214 100%);
    border: 1px solid #2C2C2E;
    border-radius: 20px;
    padding: 22px 26px;
    margin-bottom: 18px;
  }
  .ios-title {
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #FFFFFF;
    margin: 0 0 6px 0;
  }
  .ios-sub {
    font-size: 0.92rem;
    color: #98989D;
    margin: 0;
  }
  .ios-status-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 14px;
  }
  .ios-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #2C2C2E;
    color: #E5E5EA;
    border-radius: 999px;
    padding: 4px 12px;
    font-size: 0.78rem;
    font-weight: 500;
  }
  .ios-kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 12px;
    margin-bottom: 20px;
  }
  .ios-kpi {
    background: #1C1C1E;
    border: 1px solid #2C2C2E;
    border-radius: 16px;
    padding: 16px 18px;
  }
  .ios-kpi-label {
    font-size: 0.76rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #98989D;
    margin-bottom: 6px;
  }
  .ios-kpi-val {
    font-size: 1.55rem;
    font-weight: 700;
    color: #FFFFFF;
  }
  .ios-card {
    background: #1C1C1E;
    border: 1px solid #2C2C2E;
    border-radius: 18px;
    padding: 16px 18px;
    margin-bottom: 12px;
  }
  .ios-card-top {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    margin-bottom: 10px;
  }
  .ios-ticker {
    font-size: 1.12rem;
    font-weight: 700;
    color: #FFFFFF;
  }
  .ios-name {
    font-size: 0.82rem;
    color: #98989D;
  }
  .ios-price {
    font-size: 1.18rem;
    font-weight: 700;
    text-align: right;
    color: #FFFFFF;
  }
  .ios-ret-pos { color: #30D158; font-size: 0.82rem; font-weight: 600; text-align: right; }
  .ios-ret-neg { color: #FF453A; font-size: 0.82rem; font-weight: 600; text-align: right; }
  .sig-long { background: rgba(48, 209, 88, 0.16); color: #30D158; padding: 3px 10px; border-radius: 999px; font-size: 0.76rem; font-weight: 600; }
  .sig-short { background: rgba(255, 69, 58, 0.16); color: #FF453A; padding: 3px 10px; border-radius: 999px; font-size: 0.76rem; font-weight: 600; }
  .sig-hold { background: rgba(152, 152, 157, 0.18); color: #AEAEB2; padding: 3px 10px; border-radius: 999px; font-size: 0.76rem; font-weight: 600; }
  .sig-warn { background: rgba(255, 159, 10, 0.18); color: #FF9F0A; padding: 3px 10px; border-radius: 999px; font-size: 0.75rem; font-weight: 600; }
  .ios-meta-row {
    display: flex;
    justify-content: space-between;
    font-size: 0.80rem;
    color: #AEAEB2;
    margin-top: 8px;
    padding-top: 8px;
    border-top: 1px solid #2C2C2E;
  }
</style>
"""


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


def _render_ticker_cards(df: pd.DataFrame) -> None:
    cols = st.columns(2)
    for idx, (_, r) in enumerate(df.iterrows()):
        pred_ret = r.get("predicted_n_plus_1_return", 0.0)
        pred_price = r.get("predicted_n_plus_1_price", r["current_price"])
        ret_cls = "ios-ret-pos" if pred_ret >= 0 else "ios-ret-neg"
        sig = str(r["position_signal"]).lower()
        sig_cls = "sig-long" if sig == "long" else "sig-short" if sig == "short" else "sig-hold"
        warn_html = "<span class='sig-warn'>Divergence</span>" if r.get("disagreement_flag") else ""

        card_html = f"""
        <div class="ios-card">
          <div class="ios-card-top">
            <div>
              <div class="ios-ticker">{r['ticker']}</div>
              <div class="ios-name">{r['asset_name']}</div>
            </div>
            <div>
              <div class="ios-price">{r['current_price']:.2f}</div>
              <div class="{ret_cls}">n+1: {pred_price:.2f} ({pred_ret*100:+.2f}%)</div>
            </div>
          </div>
          <div style="display:flex; gap:6px; align-items:center; flex-wrap:wrap;">
            <span class="{sig_cls}">{r['position_signal']} &bull; {r['direction'].title()}</span>
            {warn_html}
          </div>
          <div class="ios-meta-row">
            <span>Sentiment: <strong>{r['engagement_weighted_sentiment']:+.3f}</strong></span>
            <span>S/R: <strong>{r['support_level']:.1f} / {r['resistance_level']:.1f}</strong></span>
            <span>Social: <strong>{r['social_mentions']}</strong></span>
          </div>
        </div>
        """
        with cols[idx % 2]:
            st.markdown(card_html, unsafe_allow_html=True)


def main() -> None:
    st.markdown(IOS_CSS, unsafe_allow_html=True)

    with st.sidebar:
        st.header("Live Refresh")
        st.caption(
            "Default mode loads committed `.parquet` snapshots for instant cold starts. "
            "Add your free tokens below to run a live scrape."
        )
        apify_token = st.text_input("Apify Token (optional)", type="password")
        exa_key = st.text_input("Exa API Key (optional)", type="password")
        lookback = st.slider("Lookback Window (days)", min_value=5, max_value=20, value=10)

        if st.button("Run Live Refresh", use_container_width=True):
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

    ing = manifest.get("ingestion", {})
    apify_mode = ing.get("apify", {}).get("mode", "unknown")
    exa_mode = ing.get("exa", {}).get("mode", "unknown")
    prices_mode = ing.get("prices", {}).get("mode", "unknown")

    st.markdown(
        f"""
        <div class="ios-hero">
          <div class="ios-title">TZURONI / CrowdWisdomTrading</div>
          <p class="ios-sub">HKEX &amp; KRX Multi-Source Sentiment &amp; Chronological n+1 Price Intelligence</p>
          <div class="ios-status-row">
            <span class="ios-pill">UTC Run: {manifest.get('generated_at_utc', 'N/A')[:19]}Z</span>
            <span class="ios-pill">Apify: {apify_mode}</span>
            <span class="ios-pill">Exa: {exa_mode}</span>
            <span class="ios-pill">Prices: {prices_mode}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metrics = manifest.get("validation_metrics", {})
    m = metrics.get("model", {})
    b = metrics.get("naive_baseline", {})
    audit = manifest.get("cutoff_audit", {})

    st.markdown(
        f"""
        <div class="ios-kpi-grid">
          <div class="ios-kpi"><div class="ios-kpi-label">Tracked Assets</div><div class="ios-kpi-val">{manifest.get('tickers_count', len(summary_df))}</div></div>
          <div class="ios-kpi"><div class="ios-kpi-label">Ridge Dir. Accuracy</div><div class="ios-kpi-val" style="color:#30D158;">{m.get('directional_accuracy', 0.0)*100:.1f}%</div></div>
          <div class="ios-kpi"><div class="ios-kpi-label">Naive Baseline</div><div class="ios-kpi-val">{b.get('directional_accuracy', 0.0)*100:.1f}%</div></div>
          <div class="ios-kpi"><div class="ios-kpi-label">UTC Leakage Violations</div><div class="ios-kpi-val" style="color:#0A84FF;">{audit.get('leakage_violations_detected', 0)}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_hk, tab_kr, tab_charts, tab_val, tab_audit = st.tabs(
        ["HKEX", "KRX", "Charts", "n+1 Validation", "UTC Audit"]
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
        _render_ticker_cards(hk_df)
        with st.expander("Full HKEX Table"):
            cols = [c for c in display_cols if c in hk_df.columns]
            st.dataframe(hk_df[cols], use_container_width=True, hide_index=True)

    with tab_kr:
        kr_df = summary_df[summary_df["exchange"] == "KRX"]
        _render_ticker_cards(kr_df)
        with st.expander("Full KRX Table"):
            cols = [c for c in display_cols if c in kr_df.columns]
            st.dataframe(kr_df[cols], use_container_width=True, hide_index=True)

    with tab_charts:
        sent_chart = ASSETS_DIR / "sentiment_overview.png"
        dis_chart = ASSETS_DIR / "disagreement_and_signals.png"
        if sent_chart.exists():
            st.image(str(sent_chart), use_container_width=True)
        if dis_chart.exists():
            st.image(str(dis_chart), use_container_width=True)

    with tab_val:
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
        a1, a2, a3 = st.columns(3)
        a1.metric(
            "Dropped After Close (Social / News)",
            f"{audit.get('social_dropped_after_latest_close', 0)} / {audit.get('news_dropped_after_latest_close', 0)}",
        )
        a2.metric(
            "Shifted to Next Bar (Social / News)",
            f"{audit.get('social_shifted_to_next_bar', 0)} / {audit.get('news_shifted_to_next_bar', 0)}",
        )
        a3.metric("Leakage Violations", audit.get("leakage_violations_detected", 0))
        with st.expander("Full Reproducibility Manifest (JSON)"):
            st.json(manifest)


if __name__ == "__main__":
    main()
