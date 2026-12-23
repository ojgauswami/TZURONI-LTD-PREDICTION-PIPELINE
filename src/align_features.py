"""UTC feature alignment, leak-free cutoff audit, and per-ticker summary extraction."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from src.config import TICKER_MAP
from src.sentiment import classify_direction


def align_and_extract_features(
    prices_df: pd.DataFrame,
    social_df: pd.DataFrame,
    news_df: pd.DataFrame,
    lookback_days: int = 10,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Align social and news items to OHLCV bars using strict UTC bar-close cutoffs.

    Returns:
        panel_df: Daily per-ticker panel with technical + sentiment features and next-bar targets.
        ticker_summary_df: Latest per-ticker extraction table ready for reporting & sorting.
        cutoff_audit: Leak-free UTC cutoff statistics.
    """
    prices = prices_df.copy()
    prices["bar_close_utc"] = pd.to_datetime(prices["bar_close_utc"], utc=True)
    prices = prices.sort_values(["ticker", "bar_close_utc"]).reset_index(drop=True)

    social = social_df.copy()
    if not social.empty:
        social["published_at_utc"] = pd.to_datetime(social["published_at_utc"], utc=True)
    news = news_df.copy()
    if not news.empty:
        news["published_at_utc"] = pd.to_datetime(news["published_at_utc"], utc=True)

    audit: Dict[str, Any] = {
        "social_total": int(len(social)),
        "news_total": int(len(news)),
        "social_dropped_after_latest_close": 0,
        "news_dropped_after_latest_close": 0,
        "social_shifted_to_next_bar": 0,
        "news_shifted_to_next_bar": 0,
        "leakage_violations_detected": 0,
    }

    panel_frames = []
    summary_rows = []

    for ticker, p_grp in prices.groupby("ticker", sort=False):
        p_grp = p_grp.sort_values("bar_close_utc").reset_index(drop=True)
        bar_closes = p_grp["bar_close_utc"].to_numpy()
        n_bars = len(p_grp)

        # Technical indicators (strictly causal up to bar n)
        p_grp["ret_1d"] = p_grp["close"].pct_change().fillna(0.0)
        p_grp["ret_3d"] = p_grp["close"].pct_change(3).fillna(0.0)
        p_grp["vol_5d"] = p_grp["ret_1d"].rolling(5, min_periods=1).std().fillna(0.0)

        delta = p_grp["close"].diff().fillna(0.0)
        gain = delta.clip(lower=0.0).rolling(5, min_periods=1).mean()
        loss = (-delta.clip(upper=0.0)).rolling(5, min_periods=1).mean()
        rs = gain / loss.replace(0.0, np.nan)
        p_grp["rsi_5"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0) / 100.0

        p_grp["support_level"] = p_grp["low"].rolling(lookback_days, min_periods=1).min()
        p_grp["resistance_level"] = p_grp["high"].rolling(lookback_days, min_periods=1).max()
        p_grp["dist_support"] = (p_grp["close"] - p_grp["support_level"]) / p_grp["close"].replace(0.0, np.nan)
        p_grp["dist_resistance"] = (p_grp["resistance_level"] - p_grp["close"]) / p_grp["close"].replace(0.0, np.nan)
        p_grp[["dist_support", "dist_resistance"]] = p_grp[["dist_support", "dist_resistance"]].fillna(0.0)

        # Assign social items to first bar with published_at_utc <= bar_close_utc[i]
        t_soc = social[social["ticker"] == ticker].copy() if not social.empty else pd.DataFrame()
        t_news = news[news["ticker"] == ticker].copy() if not news.empty else pd.DataFrame()

        soc_bar_idx = np.full(len(t_soc), -1, dtype=int)
        if not t_soc.empty:
            pub_arr = t_soc["published_at_utc"].to_numpy()
            idx_arr = np.searchsorted(bar_closes, pub_arr, side="left")
            dropped_mask = idx_arr >= n_bars
            audit["social_dropped_after_latest_close"] += int(dropped_mask.sum())
            # Count items published on same calendar date as bar[i-1] but after bar[i-1]'s close -> shifted
            for k, idx_val in enumerate(idx_arr):
                if not dropped_mask[k]:
                    soc_bar_idx[k] = int(idx_val)
                    if idx_val > 0 and pd.Timestamp(pub_arr[k]).date() == pd.Timestamp(bar_closes[idx_val - 1]).date():
                        audit["social_shifted_to_next_bar"] += 1
            t_soc["bar_idx"] = soc_bar_idx
            t_soc = t_soc[t_soc["bar_idx"] >= 0]

        news_bar_idx = np.full(len(t_news), -1, dtype=int)
        if not t_news.empty:
            pub_arr = t_news["published_at_utc"].to_numpy()
            idx_arr = np.searchsorted(bar_closes, pub_arr, side="left")
            dropped_mask = idx_arr >= n_bars
            audit["news_dropped_after_latest_close"] += int(dropped_mask.sum())
            for k, idx_val in enumerate(idx_arr):
                if not dropped_mask[k]:
                    news_bar_idx[k] = int(idx_val)
                    if idx_val > 0 and pd.Timestamp(pub_arr[k]).date() == pd.Timestamp(bar_closes[idx_val - 1]).date():
                        audit["news_shifted_to_next_bar"] += 1
            t_news["bar_idx"] = news_bar_idx
            t_news = t_news[t_news["bar_idx"] >= 0]

        # Aggregate per-bar sentiment
        bar_sent = np.zeros(n_bars)
        bar_eng_sent = np.zeros(n_bars)
        bar_mentions = np.zeros(n_bars, dtype=int)
        bar_disagreement = np.zeros(n_bars)

        for i in range(n_bars):
            s_i = t_soc[t_soc["bar_idx"] == i] if not t_soc.empty else pd.DataFrame()
            n_i = t_news[t_news["bar_idx"] == i] if not t_news.empty else pd.DataFrame()

            s_mean = float(s_i["sentiment"].mean()) if not s_i.empty else np.nan
            n_mean = float(n_i["sentiment"].mean()) if not n_i.empty else np.nan

            if not s_i.empty:
                weights = s_i["engagement"].astype(float).clip(lower=1.0)
                s_eng = float(np.average(s_i["sentiment"], weights=weights))
            else:
                s_eng = np.nan

            vals = [v for v in (s_mean, n_mean) if not np.isnan(v)]
            bar_sent[i] = float(np.mean(vals)) if vals else 0.0

            eng_vals = []
            eng_weights = []
            if not np.isnan(s_eng):
                eng_vals.append(s_eng)
                eng_weights.append(1.0)
            if not np.isnan(n_mean):
                eng_vals.append(n_mean)
                eng_weights.append(1.5)
            bar_eng_sent[i] = float(np.average(eng_vals, weights=eng_weights)) if eng_vals else 0.0
            bar_mentions[i] = int(len(s_i))
            if not np.isnan(s_mean) and not np.isnan(n_mean):
                bar_disagreement[i] = abs(s_mean - n_mean)

        p_grp["bar_sentiment"] = bar_sent
        p_grp["bar_eng_sentiment"] = bar_eng_sent
        p_grp["bar_mentions"] = bar_mentions
        p_grp["bar_disagreement"] = bar_disagreement

        # Target n+1 (strictly shifted backward so row n predicts n+1)
        p_grp["next_close"] = p_grp["close"].shift(-1)
        p_grp["next_return"] = (p_grp["next_close"] - p_grp["close"]) / p_grp["close"]

        panel_frames.append(p_grp)

        # Lookback window extraction for latest summary
        latest_close_utc = p_grp["bar_close_utc"].iloc[-1]
        cutoff_start = latest_close_utc - pd.Timedelta(days=lookback_days)

        win_soc = (
            t_soc[t_soc["published_at_utc"] >= cutoff_start]
            if not t_soc.empty
            else pd.DataFrame()
        )
        win_news = (
            t_news[t_news["published_at_utc"] >= cutoff_start]
            if not t_news.empty
            else pd.DataFrame()
        )

        # Verify no item in summary exceeds latest_close_utc
        if not win_soc.empty and (win_soc["published_at_utc"] > latest_close_utc).any():
            audit["leakage_violations_detected"] += 1
        if not win_news.empty and (win_news["published_at_utc"] > latest_close_utc).any():
            audit["leakage_violations_detected"] += 1

        retail_sent = float(win_soc["sentiment"].mean()) if not win_soc.empty else 0.0
        news_sent = float(win_news["sentiment"].mean()) if not win_news.empty else 0.0

        combined_scores = []
        if not win_soc.empty:
            combined_scores.extend(win_soc["sentiment"].tolist())
        if not win_news.empty:
            combined_scores.extend(win_news["sentiment"].tolist())
        sentiment_score = float(np.mean(combined_scores)) if combined_scores else 0.0

        if not win_soc.empty:
            w_soc = win_soc["engagement"].astype(float).clip(lower=1.0)
            soc_eng_sent = float(np.average(win_soc["sentiment"], weights=w_soc))
        else:
            soc_eng_sent = 0.0

        if not win_soc.empty and not win_news.empty:
            eng_weighted_sent = float(0.65 * soc_eng_sent + 0.35 * news_sent)
            disagreement_idx = abs(retail_sent - news_sent)
        elif not win_soc.empty:
            eng_weighted_sent = soc_eng_sent
            disagreement_idx = 0.0
        elif not win_news.empty:
            eng_weighted_sent = news_sent
            disagreement_idx = 0.0
        else:
            eng_weighted_sent = 0.0
            disagreement_idx = 0.0

        direction = classify_direction(eng_weighted_sent, threshold=0.05)
        latest_row = p_grp.iloc[-1]
        current_price = float(latest_row["close"])
        support_lvl = float(latest_row["support_level"])
        resistance_lvl = float(latest_row["resistance_level"])

        if direction == "bullish" and eng_weighted_sent >= 0.08:
            pos_signal = "Long"
        elif direction == "bearish" and eng_weighted_sent <= -0.08:
            pos_signal = "Short"
        else:
            pos_signal = "Hold"

        spec = TICKER_MAP[ticker]
        summary_rows.append(
            {
                "ticker": ticker,
                "asset_name": spec.asset_name,
                "exchange": spec.exchange,
                "current_price": round(current_price, 2),
                "sentiment_score": round(sentiment_score, 4),
                "engagement_weighted_sentiment": round(eng_weighted_sent, 4),
                "retail_sentiment": round(retail_sent, 4),
                "news_sentiment": round(news_sent, 4),
                "disagreement_index": round(disagreement_idx, 4),
                "disagreement_flag": bool(disagreement_idx >= 0.20),
                "direction": direction,
                "position_signal": pos_signal,
                "support_level": round(support_lvl, 2),
                "resistance_level": round(resistance_lvl, 2),
                "social_mentions": int(len(win_soc)),
                "news_mentions": int(len(win_news)),
            }
        )

    panel_df = pd.concat(panel_frames, ignore_index=True)
    ticker_summary_df = pd.DataFrame(summary_rows)
    return panel_df, ticker_summary_df, audit
