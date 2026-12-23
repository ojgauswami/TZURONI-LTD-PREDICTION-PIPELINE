# Project Guide: TZURONI LTD. / CrowdWisdomTrading Sentiment & $n+1$ Forecast

Welcome! This document explains **everything** about this project in plain, human language: what it does, how every file fits together, what problems we ran into while building it and how we fixed them, and the exact steps you need to take next before submitting.

---

## 1. What This Project Is About (Plain English)
This project tracks **10 major Asian stocks**:
- **5 in Hong Kong (HKEX):** Tencent (`0700.HK`), Alibaba (`9988.HK`), Meituan (`3690.HK`), BYD (`1211.HK`), HSBC (`0005.HK`)
- **5 in South Korea (KRX):** Samsung Electronics (`005930.KS`), SK Hynix (`000660.KS`), NAVER (`035420.KS`), Kakao (`035720.KS`), Hyundai Motor (`005380.KS`)

Every time you run it, it:
1. **Collects social chatter** (from 2 sources per exchange: Telegram + LIHKG/AAStocks for Hong Kong; Naver Finance + Telegram for South Korea).
2. **Collects recent financial news** (via Exa.com).
3. **Downloads daily stock prices** (via Yahoo Finance / `yfinance`).
4. **Scores the mood** (bullish, bearish, or neutral) and weights it by engagement (likes, replies, forwards).
5. **Checks for retail-vs-news disagreement** (flags when retail forums and news headlines point in opposite directions).
6. **Predicts tomorrow's ($n+1$) return and price** and checks how accurate those predictions are on past days compared to a simple "no change" guess.
7. **Publishes the results** to a live interactive web app (`app.py`) and a single-file HTML report (`docs/report.html`).

---

## 2. Problems We Faced, Why They Happened, and How We Solved Them

### Problem 1: Timezone & "Future Leakage" (Cheating by Accident)
- **Why it happens:** Hong Kong's market closes at `08:00 UTC` and South Korea's closes at `06:30 UTC`, while social posts and news articles arrive 24 hours a day. If you group posts by calendar date alone, a post published *after* the market closed gets used to predict that same day's close—which is cheating in a backtest.
- **How we solved it:** In `src/align_features.py`, every post and news article is converted to UTC and assigned to the **first trading bar whose close is at or after the post's timestamp** (`published_at_utc <= bar_close_utc[i]`). Any post published after the latest market close is dropped from historical backtesting, and every run records the exact counts in `artifacts/run_manifest.json` (`leakage_violations_detected: 0`).

### Problem 2: Free-Tier API Keys, Rate Limits, and Cold Starts
- **Why it happens:** Apify and Exa require API keys and have free-tier rate limits. If the Streamlit app tried to scrape 10 stocks live every time a reviewer opened the link, it would be slow, hit rate limits, or crash without keys.
- **How we solved it:**
  - `src/ingest_apify.py`, `src/ingest_exa.py`, and `src/ingest_prices.py` all support **snapshot fallback**: if live keys are missing or a call fails, they cleanly load or generate snapshots in `data/snapshots/`.
  - `app.py` loads those fast `.parquet` snapshots by default on startup, and gives the user an optional sidebar form to paste their own `APIFY_TOKEN` and `EXA_API_KEY` for a live refresh.

### Problem 3: `pytest` Could Not Find `src`
- **Why it happened:** When we first ran `pytest -v` directly from the terminal, Python raised `ModuleNotFoundError: No module named 'src'` because `pytest` does not automatically add the current folder to Python's import path unless configured.
- **How we solved it:** We added `pyproject.toml` with `pythonpath = ["."]` and `testpaths = ["tests"]`. After that, `pytest -v` ran cleanly and all **4/4 tests passed**.

### Problem 4: Keeping HTML Reports Portable (No Broken Images)
- **Why it happens:** Static HTML pages often break on GitHub Pages if image paths (`../assets/chart.png`) don't match the hosted URL structure.
- **How we solved it:** `src/report_generator.py` still saves the PNG charts in `assets/` for inspection, **and** embeds them directly inside `docs/report.html` as base64 images so `docs/report.html` works as a single self-contained file anywhere.

---

## 3. Every File in This Project (What Each One Does)

| File / Folder | Purpose |
| :--- | :--- |
| `src/config.py` | Stores the 10 tickers, keywords, default Apify Actor IDs, and environment settings. |
| `src/sentiment.py` | Scores text from `-1.0` (bearish) to `+1.0` (bullish) using VADER + financial keywords. |
| `src/ingest_apify.py` | Pulls social posts from Apify (or falls back to `data/snapshots/social_snapshot.parquet`). |
| `src/ingest_exa.py` | Pulls news headlines & highlights from Exa.com (or falls back to `data/snapshots/news_snapshot.parquet`). |
| `src/ingest_prices.py` | Downloads daily stock prices via `yfinance` and normalizes bar closes to UTC. |
| `src/align_features.py` | Enforces the leak-free UTC cutoff, builds daily features, and extracts per-ticker signals + support/resistance. |
| `src/model_n_plus_1.py` | Trains a chronological Ridge regression model (`shuffle=False`) and compares it to a naive baseline. |
| `src/report_generator.py` | Sorts tickers per exchange, generates 3 PNG charts in `assets/`, and builds `docs/report.html`. |
| `src/pipeline.py` | Runs all steps end-to-end and saves `artifacts/run_manifest.json`. |
| `app.py` | The interactive Streamlit web dashboard. |
| `tests/test_pipeline.py` | Automated tests checking config, zero data leakage, sorting, modeling, and `app.py` imports. |
| `artifacts/run_manifest.json` | Audit log of the last run (timestamps, row counts, Actor IDs, fallback status, and accuracy metrics). |
| `data/snapshots/*.parquet` | Saved datasets so the app and tests run fast without needing live API calls every time. |
| `.github/workflows/snapshot_refresh.yml` | Optional GitHub Actions schedule to refresh snapshots automatically on weekdays. |
| `.env.example` | Template showing where to put your `APIFY_TOKEN` and `EXA_API_KEY` locally (never commit `.env`). |
| `EMAIL_SUBMISSION_TEMPLATE.md` | Ready-to-send email draft for `gilad@crowdwisdomtrading.com`. |

---

## 4. Current Verified Status (From Our Dry Run)
- **Prices:** Live `yfinance` data (`325` daily bars across `10` tickers).
- **Social & News (Dry Run):** Used generated fallback snapshots (`1,019` social posts, `179` news items) because `.env` did not have live keys yet.
- **Leakage Check:** `0` leakage violations (`108` social and `21` news items after the latest close were safely dropped).
- **Validation Metrics (100 out-of-sample test bars):**
  - **Ridge Model Directional Accuracy:** `55.0%`
  - **Naive Persistence Baseline:** `47.0%`
- **Tests:** `4 passed` via `pytest -v`.

---

## 5. What To Do Next (Step-by-Step Until Submission)

1. **Get Your Free API Keys (if you haven't already):**
   - Sign up for a free **Apify** account and copy your `APIFY_TOKEN`.
   - Sign up for a free **Exa.ai** account and copy your `EXA_API_KEY`.
2. **Run One Real Live Scrape:**
   - Copy `.env.example` to `.env` and paste your `APIFY_TOKEN` and `EXA_API_KEY` (and update `APIFY_ACTOR_IDS` if you pick specific Apify actors).
   - Run: `python -m src.pipeline`
   - Open `artifacts/run_manifest.json` and check that `"apify"` shows `"live_apify"` and `"exa"` shows `"live_exa"` (meaning real data was saved into `data/snapshots/` and `docs/report.html`).
   - Run `pytest -v` again to make sure all 4 tests still pass.
3. **Push to GitHub Safely:**
   - Create a GitHub repository and push your code.
   - Make sure `.env` is **not** uploaded (`.gitignore` already blocks it).
   - In GitHub **Settings -> Pages**, set Source to `Deploy from a branch`, choose `main` and `/docs`. Your report will go live at `https://<your-username>.github.io/<your-repo>/report.html`.
4. **Deploy the Live App on Streamlit Community Cloud (Free):**
   - Go to [share.streamlit.io](https://share.streamlit.io), connect your GitHub repo, and set the main file to `app.py`.
   - Open the deployed link in an incognito browser tab to confirm it loads cleanly.
5. **Send the Submission Email (Before December 27, 2026):**
   - Open `EMAIL_SUBMISSION_TEMPLATE.md`, fill in your name, GitHub link, Streamlit link, GitHub Pages link, and your free Apify/Exa tokens, and email it to `gilad@crowdwisdomtrading.com`.
