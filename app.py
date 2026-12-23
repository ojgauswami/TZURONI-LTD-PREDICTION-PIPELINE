"""Apple macOS / iOS Stocks-inspired Streamlit dashboard for TZURONI LTD. / CrowdWisdomTrading."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import List

import altair as alt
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

APPLE_CSS = """
<style>
  #MainMenu, footer { visibility: hidden; height: 0; }
  header[data-testid="stHeader"] { background: transparent !important; }
  .block-container { padding: 3.0rem 1.5rem 2.5rem 1.5rem; max-width: 1320px; }
  html, body, [class*="css"] {
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Segoe UI", Roboto, sans-serif;
    font-variant-numeric: tabular-nums;
  }
  .stApp { background-color: #000000; color: #F5F5F7; }

  .apple-glass-header {
    background: rgba(28, 28, 30, 0.78);
    backdrop-filter: blur(22px);
    -webkit-backdrop-filter: blur(22px);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 22px;
    padding: 20px 26px;
    margin-bottom: 18px;
  }
  .apple-title-row { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }
  .apple-title { font-size: 1.7rem; font-weight: 700; letter-spacing: -0.025em; color: #FFFFFF; margin: 0; }
  .apple-sub { font-size: 0.9rem; color: #98989D; margin: 4px 0 0 0; }
  .live-badge {
    display: inline-flex; align-items: center; gap: 7px;
    background: rgba(48, 209, 88, 0.14); color: #30D158;
    border: 1px solid rgba(48, 209, 88, 0.30);
    border-radius: 999px; padding: 5px 13px; font-size: 0.78rem; font-weight: 600;
  }
  .live-dot { width: 7px; height: 7px; border-radius: 50%; background: #30D158; display: inline-block; }

  .pill-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
  .mac-pill {
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.08);
    color: #D1D1D6; border-radius: 999px; padding: 4px 11px; font-size: 0.76rem; font-weight: 500;
  }

  .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 20px; }
  .kpi-card {
    background: rgba(28, 28, 30, 0.85);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 18px; padding: 15px 18px;
  }
  .kpi-label { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; color: #8E8E93; margin-bottom: 5px; }
  .kpi-val { font-size: 1.55rem; font-weight: 700; color: #FFFFFF; letter-spacing: -0.02em; }

  .cards-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 14px; margin-bottom: 14px; }
  .stock-card {
    background: rgba(28, 28, 30, 0.92);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 20px; padding: 16px 18px;
    transition: border-color 0.2s ease, transform 0.15s ease;
  }
  .stock-card:hover { border-color: rgba(10, 132, 255, 0.45); transform: translateY(-1px); }
  .stock-grid { display: grid; grid-template-columns: minmax(0, 1.15fr) auto minmax(0, 1fr); align-items: center; gap: 10px; }
  .stock-ticker { font-size: 1.10rem; font-weight: 700; color: #FFFFFF; letter-spacing: -0.01em; }
  .stock-name { font-size: 0.79rem; color: #8E8E93; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .stock-price { font-size: 1.12rem; font-weight: 700; color: #FFFFFF; text-align: right; }
  .chg-pos {
    display: inline-block; background: rgba(48, 209, 88, 0.16); color: #30D158;
    border-radius: 8px; padding: 2px 8px; font-size: 0.78rem; font-weight: 600;
  }
  .chg-neg {
    display: inline-block; background: rgba(255, 69, 58, 0.16); color: #FF453A;
    border-radius: 8px; padding: 2px 8px; font-size: 0.78rem; font-weight: 600;
  }
  .sig-long { background: rgba(48, 209, 88, 0.15); color: #30D158; padding: 3px 9px; border-radius: 999px; font-size: 0.73rem; font-weight: 600; white-space: nowrap; }
  .sig-short { background: rgba(255, 69, 58, 0.15); color: #FF453A; padding: 3px 9px; border-radius: 999px; font-size: 0.73rem; font-weight: 600; white-space: nowrap; }
  .sig-hold { background: rgba(142, 142, 147, 0.18); color: #AEAEB2; padding: 3px 9px; border-radius: 999px; font-size: 0.73rem; font-weight: 600; white-space: nowrap; }
  .sig-warn { background: rgba(255, 159, 10, 0.18); color: #FF9F0A; padding: 3px 9px; border-radius: 999px; font-size: 0.72rem; font-weight: 600; white-space: nowrap; }

  .stock-footer {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px;
    margin-top: 10px; padding-top: 9px; border-top: 1px solid rgba(255, 255, 255, 0.07);
    font-size: 0.78rem; color: #AEAEB2;
  }
  @media (max-width: 640px) {
    .block-container { padding: 2.6rem 0.75rem 2rem 0.75rem !important; }
    .apple-glass-header { padding: 14px 15px; border-radius: 16px; margin-bottom: 12px; }
    .apple-title { font-size: 1.25rem; }
    .apple-sub { font-size: 0.80rem; }
    .kpi-grid { grid-template-columns: repeat(2, 1fr); gap: 8px; margin-bottom: 14px; }
    .kpi-card { padding: 11px 13px; border-radius: 14px; }
    .kpi-val { font-size: 1.25rem; }
    .cards-grid { grid-template-columns: 1fr; gap: 10px; }
    .stock-card { padding: 13px 14px; border-radius: 16px; }
    .stock-grid { grid-template-columns: minmax(0, 1fr) auto; gap: 8px; }
    .stock-spark { display: none; }
    .stock-ticker { font-size: 1.02rem; }
    .stock-price { font-size: 1.04rem; }
    .chg-pos, .chg-neg { font-size: 0.72rem; padding: 2px 6px; }
    .stock-footer { font-size: 0.73rem; }
  }
  .news-card {
    background: rgba(28, 28, 30, 0.75);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px; padding: 13px 16px; margin-bottom: 10px;
  }
  .news-title { font-size: 0.92rem; font-weight: 600; color: #FFFFFF; text-decoration: none; }
  .news-meta { font-size: 0.75rem; color: #8E8E93; margin-top: 4px; }
</style>
"""


def _load_artifacts():
    summary_path = SNAPSHOT_DIR / "latest_summary.parquet"
    manifest_path = ARTIFACTS_DIR / "run_manifest.json"
    panel_path = SNAPSHOT_DIR / "panel.parquet"
    oos_path = SNAPSHOT_DIR / "oos_predictions.parquet"
    news_path = SNAPSHOT_DIR / "news_snapshot.parquet"

    if not summary_path.exists() or not manifest_path.exists():
        run_pipeline()

    summary_df = pd.read_parquet(summary_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    panel_df = pd.read_parquet(panel_path) if panel_path.exists() else pd.DataFrame()
    oos_df = pd.read_parquet(oos_path) if oos_path.exists() else pd.DataFrame()
    news_df = pd.read_parquet(news_path) if news_path.exists() else pd.DataFrame()
    return summary_df, manifest, panel_df, oos_df, news_df


def _svg_sparkline(closes: List[float], positive: bool, uid: str) -> str:
    if len(closes) < 2:
        return ""
    w, h = 110, 36
    min_v, max_v = min(closes), max(closes)
    span = max(max_v - min_v, 1e-6)
    pts = []
    for i, val in enumerate(closes):
        x = (i / (len(closes) - 1)) * w
        y = h - 4 - ((val - min_v) / span) * (h - 8)
        pts.append(f"{x:.1f},{y:.1f}")
    poly = " ".join(pts)
    area = f"0,{h} {poly} {w},{h}"
    stroke = "#30D158" if positive else "#FF453A"
    return (
        f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">'
        f'<defs><linearGradient id="g_{uid}" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{stroke}" stop-opacity="0.35"/>'
        f'<stop offset="100%" stop-color="{stroke}" stop-opacity="0.0"/>'
        f'</linearGradient></defs>'
        f'<polygon points="{area}" fill="url(#g_{uid})"/>'
        f'<polyline points="{poly}" fill="none" stroke="{stroke}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
        f'</svg>'
    )


def _render_stock_cards(df: pd.DataFrame, panel_df: pd.DataFrame) -> None:
    cards: List[str] = []
    for _, r in df.iterrows():
        ticker = r["ticker"]
        pred_ret = float(r.get("predicted_n_plus_1_return", 0.0) or 0.0)
        pred_price = float(r.get("predicted_n_plus_1_price", r["current_price"]) or r["current_price"])
        positive = pred_ret >= 0
        chg_cls = "chg-pos" if positive else "chg-neg"

        closes: List[float] = []
        if not panel_df.empty:
            t_panel = panel_df[panel_df["ticker"] == ticker].sort_values("bar_close_utc")
            closes = t_panel["close"].tail(25).astype(float).tolist()
        spark_svg = _svg_sparkline(closes, positive, ticker.replace(".", "_"))

        sig = str(r["position_signal"]).lower()
        sig_cls = "sig-long" if sig == "long" else "sig-short" if sig == "short" else "sig-hold"
        warn_html = "<span class='sig-warn'>Divergence</span>" if r.get("disagreement_flag") else ""

        cards.append(
            '<div class="stock-card">'
            '<div class="stock-grid">'
            f'<div><div class="stock-ticker">{ticker}</div><div class="stock-name">{r["asset_name"]}</div></div>'
            f'<div class="stock-spark" style="text-align:center;">{spark_svg}</div>'
            f'<div style="text-align:right;"><div class="stock-price">{r["current_price"]:.2f}</div>'
            f'<span class="{chg_cls}">n+1 {pred_ret*100:+.2f}% ({pred_price:.2f})</span></div>'
            '</div>'
            '<div class="stock-footer">'
            f'<div style="display:flex; gap:6px; align-items:center;">'
            f'<span class="{sig_cls}">{r["position_signal"]} &bull; {r["direction"].title()}</span>'
            f'{warn_html}</div>'
            f'<span>Sent: <strong>{r["engagement_weighted_sentiment"]:+.3f}</strong> &bull; '
            f'S/R: <strong>{r["support_level"]:.1f}/{r["resistance_level"]:.1f}</strong></span>'
            '</div></div>'
        )
    st.markdown(f'<div class="cards-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def _render_ticker_detail(ticker: str, summary_df: pd.DataFrame, panel_df: pd.DataFrame, news_df: pd.DataFrame) -> None:
    row = summary_df[summary_df["ticker"] == ticker].iloc[0]
    t_panel = panel_df[panel_df["ticker"] == ticker].sort_values("bar_close_utc").copy()

    if not t_panel.empty:
        t_panel["Date"] = pd.to_datetime(t_panel["bar_close_utc"]).dt.strftime("%Y-%m-%d")
        is_up = float(row.get("predicted_n_plus_1_return", 0.0) or 0.0) >= 0
        accent = "#30D158" if is_up else "#FF453A"

        base = alt.Chart(t_panel).encode(
            x=alt.X("Date:N", axis=alt.Axis(labelAngle=-35, labelColor="#8E8E93", title=None)),
            tooltip=["Date:N", alt.Tooltip("close:Q", format=".2f", title="Close"), alt.Tooltip("bar_sentiment:Q", format="+.3f", title="Sentiment")],
        )
        area = base.mark_area(
            line={"color": accent, "width": 2.5},
            color=alt.Gradient(
                gradient="linear",
                stops=[alt.GradientStop(color=accent, offset=0), alt.GradientStop(color="rgba(0,0,0,0)", offset=1)],
                x1=1, x2=1, y1=0, y2=1,
            ),
        ).encode(
            y=alt.Y("close:Q", scale=alt.Scale(zero=False), axis=alt.Axis(labelColor="#8E8E93", gridColor="#2C2C2E", title="Price"))
        )
        sup_line = alt.Chart(pd.DataFrame({"y": [row["support_level"]]})).mark_rule(color="#0A84FF", strokeDash=[4, 4]).encode(y="y:Q")
        res_line = alt.Chart(pd.DataFrame({"y": [row["resistance_level"]]})).mark_rule(color="#FF9F0A", strokeDash=[4, 4]).encode(y="y:Q")

        chart = (area + sup_line + res_line).properties(height=300).configure_view(strokeWidth=0).configure(background="#000000")
        st.altair_chart(chart, use_container_width=True)
        st.caption(f"Dashed blue = Support ({row['support_level']:.2f})  |  Dashed amber = Resistance ({row['resistance_level']:.2f})")

    if not news_df.empty:
        t_news = news_df[news_df["ticker"] == ticker].sort_values("published_at_utc", ascending=False).head(5)
        if not t_news.empty:
            st.markdown("#### Recent Exa News")
            for _, nr in t_news.iterrows():
                s_val = float(nr.get("sentiment", 0.0) if pd.notna(nr.get("sentiment")) else 0.0)
                s_cls = "chg-pos" if s_val >= 0.05 else "chg-neg" if s_val <= -0.05 else "sig-hold"
                raw_url = nr.get("url", "")
                url = str(raw_url).strip() if pd.notna(raw_url) and str(raw_url).strip().startswith("http") else "#"
                title = str(nr.get("title") or "News Article")
                pub = str(nr.get("published_at_utc", ""))[:16]
                news_html = (
                    '<div class="news-card">'
                    f'<a class="news-title" href="{url}" target="_blank">{title}</a>'
                    f'<div class="news-meta">{pub} UTC &nbsp;&bull;&nbsp; <span class="{s_cls}">{s_val:+.2f}</span></div>'
                    '</div>'
                )
                st.markdown(news_html, unsafe_allow_html=True)


def _market_status_badge(exchange: str) -> str:
    now_utc = datetime.now(timezone.utc)
    if now_utc.weekday() >= 5:
        return '<span class="mac-pill">Market Closed &middot; Review Mode</span>'
    hhmm = now_utc.hour * 60 + now_utc.minute
    if exchange == "HKEX":
        is_open = (90 <= hhmm <= 240) or (300 <= hhmm <= 480)  # 01:30-04:00, 05:00-08:00 UTC
    else:
        is_open = 0 <= hhmm <= 390  # KRX: 00:00-06:30 UTC
    if is_open:
        return '<span class="live-badge"><span class="live-dot"></span>Market Open</span>'
    return '<span class="mac-pill">Market Closed &middot; Review Mode</span>'


def main() -> None:
    st.markdown(APPLE_CSS, unsafe_allow_html=True)

    with st.sidebar:
        st.header("Live Refresh")
        st.caption("Default view loads committed `.parquet` snapshots instantly. Supply free tokens below for a live run.")
        apify_token = st.text_input("Apify Token (optional)", type="password")
        exa_key = st.text_input("Exa API Key (optional)", type="password")
        lookback = st.slider("Lookback Window (days)", min_value=5, max_value=20, value=10)
        if st.button("Run Live Refresh", use_container_width=True):
            with st.spinner("Running ingestion, UTC alignment, and n+1 validation..."):
                run_pipeline(
                    PipelineConfig(
                        lookback_days=lookback,
                        apify_token=apify_token.strip(),
                        exa_api_key=exa_key.strip(),
                        use_snapshot_fallback=True,
                    )
                )
            st.success("Refresh complete!")

    summary_df, manifest, panel_df, oos_df, news_df = _load_artifacts()
    if summary_df.empty:
        st.warning("No ticker summary data available. Click 'Run Live Refresh' in the sidebar.")
        return

    ing = manifest.get("ingestion", {})
    apify_mode = ing.get("apify", {}).get("mode", "unknown")
    exa_mode = ing.get("exa", {}).get("mode", "unknown")
    prices_mode = ing.get("prices", {}).get("mode", "unknown")
    if exa_mode == "cached_snapshot" and not news_df.empty and "is_fallback" in news_df.columns:
        if not bool(news_df["is_fallback"].all()):
            exa_mode = "live_exa_snapshot"

    header_html = (
        '<div class="apple-glass-header">'
        '<div class="apple-title-row">'
        '<div><div class="apple-title">TZURONI &middot; CrowdWisdomTrading</div>'
        '<p class="apple-sub">HKEX &amp; KRX Multi-Source Sentiment &amp; Chronological n+1 Price Intelligence</p></div>'
        f'<div class="live-badge"><span class="live-dot"></span>UTC {manifest.get("generated_at_utc", "N/A")[:16]}Z</div>'
        '</div>'
        '<div class="pill-row">'
        f'<span class="mac-pill">Apify: {apify_mode}</span>'
        f'<span class="mac-pill">Exa: {exa_mode}</span>'
        f'<span class="mac-pill">Prices: {prices_mode}</span>'
        f'<span class="mac-pill">Lookback: {manifest.get("lookback_days", 10)}d</span>'
        '</div></div>'
    )
    st.markdown(header_html, unsafe_allow_html=True)

    metrics = manifest.get("validation_metrics", {})
    m = metrics.get("model", {})
    b = metrics.get("naive_baseline", {})
    audit = manifest.get("cutoff_audit", {})

    kpi_html = (
        '<div class="kpi-grid">'
        f'<div class="kpi-card"><div class="kpi-label">Tracked Assets</div><div class="kpi-val">{manifest.get("tickers_count", len(summary_df))}</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">Ridge Dir. Accuracy</div><div class="kpi-val" style="color:#30D158;">{m.get("directional_accuracy", 0.0)*100:.1f}%</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">Naive Baseline</div><div class="kpi-val">{b.get("directional_accuracy", 0.0)*100:.1f}%</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">UTC Leakage Violations</div><div class="kpi-val" style="color:#0A84FF;">{audit.get("leakage_violations_detected", 0)}</div></div>'
        '</div>'
    )
    st.markdown(kpi_html, unsafe_allow_html=True)

    tab_hk, tab_kr, tab_detail, tab_val, tab_audit = st.tabs(
        ["HKEX Watchlist", "KRX Watchlist", "Ticker Inspector", "n+1 Validation", "UTC Audit"]
    )

    display_cols = [
        "ticker", "asset_name", "current_price", "sentiment_score",
        "engagement_weighted_sentiment", "direction", "position_signal",
        "support_level", "resistance_level", "social_mentions",
        "disagreement_index", "disagreement_flag",
        "predicted_n_plus_1_price", "predicted_n_plus_1_return",
    ]

    with tab_hk:
        st.markdown(f'<div style="margin-bottom:10px;">{_market_status_badge("HKEX")}</div>', unsafe_allow_html=True)
        hk_df = summary_df[summary_df["exchange"] == "HKEX"]
        _render_stock_cards(hk_df, panel_df)
        with st.expander("Full HKEX Table"):
            st.dataframe(hk_df[[c for c in display_cols if c in hk_df.columns]], use_container_width=True, hide_index=True)

    with tab_kr:
        st.markdown(f'<div style="margin-bottom:10px;">{_market_status_badge("KRX")}</div>', unsafe_allow_html=True)
        kr_df = summary_df[summary_df["exchange"] == "KRX"]
        _render_stock_cards(kr_df, panel_df)
        with st.expander("Full KRX Table"):
            st.dataframe(kr_df[[c for c in display_cols if c in kr_df.columns]], use_container_width=True, hide_index=True)

    with tab_detail:
        selected = st.selectbox("Select Ticker", summary_df["ticker"].tolist())
        _render_ticker_detail(selected, summary_df, panel_df, news_df)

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
        a1.metric("Dropped After Close (Social / News)", f"{audit.get('social_dropped_after_latest_close', 0)} / {audit.get('news_dropped_after_latest_close', 0)}")
        a2.metric("Shifted to Next Bar (Social / News)", f"{audit.get('social_shifted_to_next_bar', 0)} / {audit.get('news_shifted_to_next_bar', 0)}")
        a3.metric("Leakage Violations", audit.get("leakage_violations_detected", 0))
        with st.expander("Full Reproducibility Manifest (JSON)"):
            st.json(manifest)


if __name__ == "__main__":
    main()
