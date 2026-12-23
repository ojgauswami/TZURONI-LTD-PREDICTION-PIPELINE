# TZURONI LTD. / CrowdWisdomTrading — Multi-Market Sentiment & $n+1$ Price Prediction

A reproducible, 100%-free Python pipeline and Streamlit dashboard for ingesting multi-source social & news sentiment across **HKEX** and **KRX** equities, enforcing **strict leak-free UTC bar-close alignment**, and evaluating **$n+1$ return/price forecasts** against a naive persistence baseline.

## Ticker Universe
- **HKEX (Hong Kong):** `0700.HK` (Tencent), `9988.HK` (Alibaba), `3690.HK` (Meituan), `1211.HK` (BYD), `0005.HK` (HSBC)
- **KRX (South Korea):** `005930.KS` (Samsung Electronics), `000660.KS` (SK Hynix), `035420.KS` (NAVER), `035720.KS` (Kakao), `005380.KS` (Hyundai Motor)

## Architecture & High-Signal Features
1. **Multi-Source Ingestion (10-day UTC lookback):**
   - **Social (`src/ingest_apify.py`):** Apify (`apify-client`) with configurable `APIFY_ACTOR_IDS` across 2 sources per exchange (HKEX: Telegram + LIHKG/AAStocks; KRX: Naver Finance + Telegram) and deterministic snapshot fallback.
   - **News (`src/ingest_exa.py`):** Exa.com (`exa-py`) ticker-relevant news with UTC timestamps and highlights.
   - **Prices (`src/ingest_prices.py`):** `yfinance` daily OHLCV bars normalized to exchange cash-close UTC (`08:00 UTC` for HKEX, `06:30 UTC` for KRX).
2. **Leak-Free UTC Cutoff Audit (`src/align_features.py`):**
   - Every social post and news article is assigned to the first bar `i` where `published_at_utc <= bar_close_utc[i]`. Items published after the latest bar close are dropped from historical backtest features, preventing future leakage.
3. **Engagement-Weighted Sentiment & Disagreement Index:**
   - Combines engagement-weighted social sentiment with Exa news sentiment and surfaces a `disagreement_flag` when retail forums and news diverge (`|retail - news| >= 0.20`).
4. **Chronological $n+1$ Validation (`src/model_n_plus_1.py`):**
   - Strict chronological train/test split (`shuffle=False`) using Ridge regression (`StandardScaler` + `Ridge`) compared against a naive persistence baseline on MAE, RMSE, and Directional Accuracy.
5. **Reproducibility Manifest (`artifacts/run_manifest.json`):**
   - Records exact Apify Actor IDs, UTC date ranges, row counts, fallback status, cutoff audit counts, and OOS metrics.

## Quickstart
```bash
pip install -r requirements.txt
cp .env.example .env   # Optional: add APIFY_TOKEN and EXA_API_KEY for live scraping
python -m src.pipeline
pytest -q
streamlit run app.py
```

## Outputs
- `docs/report.html` — Self-contained HTML report (GitHub Pages ready)
- `assets/*.png` — Summary sentiment, disagreement, and validation charts
- `data/snapshots/*.parquet` — Cached snapshots for fast Streamlit Community Cloud cold starts
- `artifacts/run_manifest.json` — Full run audit manifest
