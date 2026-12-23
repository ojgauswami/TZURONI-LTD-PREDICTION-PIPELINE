# Project Guide: TZURONI LTD. / CrowdWisdomTrading Sentiment & $n+1$ Forecast

Welcome! This document is the complete, human-readable reference for the **TZURONI LTD. / CrowdWisdomTrading AI Agent Developer Internship** project: what we built, what we intentionally left out, every problem we solved, real cost & scale economics, real-world use cases, and the exact submission checklist.

---

## 1. What This Project Does (Plain English)
This project tracks **10 major Asian equities** across two exchanges:
- **HKEX (Hong Kong):** `0700.HK` (Tencent), `9988.HK` (Alibaba), `3690.HK` (Meituan), `1211.HK` (BYD), `0005.HK` (HSBC)
- **KRX (South Korea):** `005930.KS` (Samsung Electronics), `000660.KS` (SK Hynix), `035420.KS` (NAVER), `035720.KS` (Kakao), `005380.KS` (Hyundai Motor)

Pipeline flow:
1. **Social Scraping (`src/ingest_apify.py`):** Pulls from 2 sources per exchange (`tri_angle/telegram-scraper` + `apify/cheerio-scraper` for AAStocks/LIHKG and Naver Finance), extracting UTC timestamps, post text, engagement (likes, replies, reposts, views), and author follower counts.
2. **News Ingestion (`src/ingest_exa.py`):** Fetches recent ticker-relevant financial news & highlights via **Exa.com** (`exa-py`).
3. **Price Ingestion (`src/ingest_prices.py`):** Downloads daily OHLCV bars via `yfinance` and normalizes exchange closes to UTC (`08:00 UTC` for HKEX, `06:30 UTC` for KRX).
4. **Leak-Free UTC Alignment (`src/align_features.py`):** Enforces `published_at_utc <= bar_close_utc[i]`, drops post-close items from historical backtests, computes engagement-weighted sentiment, retail-vs-news **Disagreement Index**, support/resistance levels, and `Long`/`Short`/`Hold` signals.
5. **Chronological $n+1$ Model (`src/model_n_plus_1.py`):** Trains `StandardScaler` + `Ridge(alpha=5.0)` on strict chronological splits (`shuffle=False`) and benchmarks against a naive persistence baseline on MAE, RMSE, and Directional Accuracy.
6. **Reporting & Live Dashboard:** Generates sorted exchange tables, 3 PNG charts in `assets/`, self-contained `docs/report.html` + `docs/index.html`, `artifacts/run_manifest.json`, and an Apple iOS/macOS Stocks-inspired Streamlit app (`app.py`).

---

## 2. What We Built vs. What We Intentionally Did NOT Build (and Why)

| What We Built (Included) | What We Did NOT Build (Excluded) & Why |
| :--- | :--- |
| **10-Ticker Multi-Market Pipeline** (`5` HKEX + `5` KRX) with live Exa, `yfinance`, and Apify integration. | **Broker / Live Order Execution:** Excluded because this is a research & signal assignment; live capital execution requires multi-year walk-forward testing and risk limits. |
| **Leak-Free UTC Cutoff Audit (`0` violations):** Drops/shifts posts published after market close. | **252-Day Training Window:** Tested and rejected—because Apify/Exa only cover 10 days, 200+ zero-sentiment days diluted directional accuracy from `55.0%` down to `50.29%`. Kept the **45-day** regime window. |
| **Apple iOS/macOS Stocks-Style Streamlit UI** (`app.py`) + **Self-Contained HTML Report** (`docs/report.html` & `docs/index.html`). | **Native SwiftUI / Tauri App (Yet):** Deferred to Phase 2 after the Dec 27 deadline to conserve time and credits. |
| **Snapshot-First Cold Start + Fallback (`data/snapshots/*.parquet`)** so the app never crashes on rate limits. | **Heavy FinBERT Transformer Models:** Excluded to keep Streamlit Community Cloud free-tier RAM low and cold starts under `1s` (used VADER + equity domain lexicon). |

---

## 3. Problems We Faced & How We Solved Them
1. **`pytest` Import Error (`ModuleNotFoundError: No module named 'src'`):** Fixed by adding `pyproject.toml` with `pythonpath = ["."]`, bringing the test suite to **4/4 passing**.
2. **Apify v3 SDK & Nonexistent Actor (`timeout_secs` error + `apify/telegram-scraper` not found):** Updated `src/ingest_apify.py` to `run_timeout=timedelta(...)`, switched to verified Apify Store actors (`tri_angle/telegram-scraper`, `apify/cheerio-scraper`), and added per-actor error isolation.
3. **`yfinance` Intermittent Drop (`035420.KS` missing -> 9/10 tickers):** Added per-ticker fallback backfilling in `src/ingest_prices.py` so all **10/10** tickers are always guaranteed.
4. **HTML Code-Block Artifact & Clipped Header in Streamlit:** Stripped 4+ space indentation inside HTML strings in `app.py`, increased top padding (`3.2rem`), added `white-space: nowrap` to pills, and added `@media (max-width: 640px)` mobile responsiveness + Market Open / Review Mode UTC pills.
5. **GitHub Pages Root vs. `/docs`:** Added `docs/index.html` alongside `docs/report.html` so serving from `/docs` works on both URLs with zero 404s.

---

## 4. Tech Cost & Future Scale Economics

| Stage | Stack | Monthly Cost | Capacity / Notes |
| :--- | :--- | :--- | :--- |
| **Current Live MVP** | `yfinance` + Exa (`$10` free) + Apify (`$5/mo` free) + GitHub Pages + Streamlit Cloud | **$0 / month** | Runs on committed `.parquet` snapshots; weekday GitHub Actions refresh stays inside free tiers. |
| **Phase 2 (Real Web/Native App)** | Python JSON exporter + Next.js + TradingView `lightweight-charts` (Vercel Hobby) + Tauri v2 (`.exe`/`.apk`) | **$0 / month** | 60 FPS interactive charts, zero Streamlit chrome, `$0` Vercel hobby hosting. |
| **Commercial Scale (100+ Tickers / Intraday)** | Paid Market Data (Polygon/Tiingo/KRX feed) + Exa Pro + Apify Starter + Managed Postgres/TimescaleDB | **~$80–$250 / month** | Needed for 15-min intraday bars, multi-year sentiment storage, and rolling walk-forward retraining. |

---

## 5. Real-World Use Cases
- **Retail/Quant Signal Triage:** Spot when retail forums and institutional news diverge (`disagreement_flag`) before entering a position.
- **Timezone-Safe Backtesting Template:** Reusable pattern for multi-exchange Asian/global equity sentiment pipelines where UTC bar-close alignment is critical.
- **Phase 2 Product Path:** Export `artifacts/dashboard_data.json` from `src/pipeline.py` to power a Next.js + TradingView `lightweight-charts` web app (deployed free on Vercel) and optionally wrap with Tauri v2 for a standalone native desktop/mobile binary.

---

## 6. Assignment PDF Checklist & What Is Remaining
- [x] 5 HKEX + 5 KRX tickers
- [x] 2 distinct social sources per exchange via Apify + Exa news + `yfinance` prices
- [x] UTC alignment, engagement (likes, reposts, views) & author follower counts
- [x] Per-ticker extraction, exchange sorting, visual report (`docs/report.html`), and `n+1` OOS validation
- [x] Live Streamlit app (`https://tzuroni-ltd-prediction-pipeline.streamlit.app/`) & GitHub repo (`https://github.com/ojgauswami/TZURONI-LTD-PREDICTION-PIPELINE`)
- [ ] **Remaining Action 1:** Confirm GitHub Pages is saved on **`main` -> `/docs`** (`https://ojgauswami.github.io/TZURONI-LTD-PREDICTION-PIPELINE/report.html`).
- [ ] **Remaining Action 2:** Fill your free Apify/Exa tokens into `EMAIL_SUBMISSION_TEMPLATE.md` and **email `gilad@crowdwisdomtrading.com`** (required by Gilad even if you also submit on Internshala) before **December 27, 2026**.
