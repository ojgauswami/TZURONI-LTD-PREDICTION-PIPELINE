Subject: AI Agent Developer Internship Assignment Submission — [Your Name]

Hi Gilad,

Please find my submission for the TZURONI LTD. / CrowdWisdomTrading AI Agent Developer internship assignment.

### Links
- **GitHub Repository:** https://github.com/ojgauswami/TZURONI-LTD-PREDICTION-PIPELINE
- **Live Streamlit Demo:** https://tzuroni-ltd-prediction-pipeline.streamlit.app/
- **Static HTML Report (GitHub Pages):** https://ojgauswami.github.io/TZURONI-LTD-PREDICTION-PIPELINE/report.html

### Free-Tier API Tokens (for Live Refresh Verification)
The live Streamlit app defaults to committed snapshot artifacts in `data/snapshots/` so it loads immediately. To test a live refresh in the Streamlit sidebar (or via `.env`), you can use these free-tier tokens:

- **APIFY_TOKEN:** `<paste-your-free-apify-token-here>`
- **EXA_API_KEY:** `<paste-your-free-exa-api-key-here>`
- **APIFY_ACTOR_IDS (used in `src/config.py`):**
  `{"hk_telegram":"tri_angle/telegram-scraper","hk_forum":"apify/cheerio-scraper","kr_naver":"apify/cheerio-scraper","kr_telegram":"tri_angle/telegram-scraper"}`

### Key Highlights
- **10 Tickers across HKEX & KRX** with 2 distinct social sources per exchange (Apify), Exa news highlights, and `yfinance` OHLCV bars normalized to UTC.
- **Leak-Free UTC Cutoff Audit:** Social/news items published after bar `n`'s close are shifted/dropped so backtests have zero future leakage (logged in `artifacts/run_manifest.json`).
- **Disagreement Index:** Flags divergence between retail forums (Naver / LIHKG-AAStocks) and Exa financial news.
- **Chronological $n+1$ Validation:** Strict chronological train/test splits (`shuffle=False`) benchmarked against a naive persistence baseline on MAE, RMSE, and Directional Accuracy.

Best regards,
[Your Name]
