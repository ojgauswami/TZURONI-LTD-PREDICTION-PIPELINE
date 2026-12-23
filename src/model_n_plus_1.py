"""Chronological n+1 return & price prediction with naive persistence baseline."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "ret_1d",
    "ret_3d",
    "vol_5d",
    "rsi_5",
    "dist_support",
    "dist_resistance",
    "bar_sentiment",
    "bar_eng_sentiment",
    "bar_mentions",
    "bar_disagreement",
]


def _directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return 0.0
    true_dir = np.sign(y_true)
    pred_dir = np.sign(y_pred)
    return float(np.mean(true_dir == pred_dir))


def train_and_evaluate_n_plus_1(
    panel_df: pd.DataFrame,
    train_ratio: float = 0.70,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Train Ridge regression on strict chronological train/test splits (zero shuffling).

    Returns:
        predictions_df: Out-of-sample test predictions per ticker & bar.
        latest_forecasts_df: Latest n+1 forecast per ticker using all historical labeled bars.
        metrics_summary: Overall & baseline comparison metrics (MAE, RMSE, Directional Accuracy).
    """
    df = panel_df.copy()
    df["bar_close_utc"] = pd.to_datetime(df["bar_close_utc"], utc=True)

    oos_frames = []
    latest_rows = []

    for ticker, grp in df.groupby("ticker", sort=False):
        grp = grp.sort_values("bar_close_utc").reset_index(drop=True)
        labeled = grp.dropna(subset=["next_return", "next_close"]).copy()
        labeled[FEATURE_COLS] = labeled[FEATURE_COLS].replace([np.inf, -np.inf], 0.0).fillna(0.0)
        if len(labeled) < 8:
            continue

        split_idx = max(5, int(len(labeled) * train_ratio))
        split_idx = min(split_idx, len(labeled) - 2)

        train_df = labeled.iloc[:split_idx]
        test_df = labeled.iloc[split_idx:].copy()

        # Verify strict chronological order (zero leakage)
        assert train_df["bar_close_utc"].max() < test_df["bar_close_utc"].min()

        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=5.0)),
            ]
        )
        model.fit(train_df[FEATURE_COLS], train_df["next_return"])

        pred_ret = np.clip(model.predict(test_df[FEATURE_COLS]), -0.15, 0.15)
        test_df["pred_return"] = pred_ret
        test_df["pred_close"] = test_df["close"] * (1.0 + pred_ret)

        # Naive persistence baseline: price[n+1] = price[n] (0.0 return), direction = sign(ret_1d)
        test_df["naive_pred_close"] = test_df["close"]
        test_df["naive_pred_return"] = 0.0
        test_df["naive_dir_proxy"] = test_df["ret_1d"]

        oos_frames.append(test_df)

        # Fit on all labeled bars to forecast n+1 from the latest bar
        full_model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=5.0)),
            ]
        )
        full_model.fit(labeled[FEATURE_COLS], labeled["next_return"])
        latest_bar = grp.iloc[[-1]].copy()
        latest_bar[FEATURE_COLS] = latest_bar[FEATURE_COLS].replace([np.inf, -np.inf], 0.0).fillna(0.0)
        latest_pred_ret = float(np.clip(full_model.predict(latest_bar[FEATURE_COLS])[0], -0.15, 0.15))
        latest_close = float(latest_bar["close"].iloc[0])

        latest_rows.append(
            {
                "ticker": ticker,
                "exchange": str(latest_bar["exchange"].iloc[0]),
                "last_bar_close_utc": latest_bar["bar_close_utc"].iloc[0].isoformat(),
                "current_price": round(latest_close, 2),
                "predicted_n_plus_1_return": round(latest_pred_ret, 5),
                "predicted_n_plus_1_price": round(latest_close * (1.0 + latest_pred_ret), 2),
            }
        )

    predictions_df = pd.concat(oos_frames, ignore_index=True) if oos_frames else pd.DataFrame()
    latest_forecasts_df = pd.DataFrame(latest_rows)

    if predictions_df.empty:
        metrics_summary: Dict[str, Any] = {
            "test_samples": 0,
            "model": {"mae_price": 0.0, "rmse_price": 0.0, "mae_return": 0.0, "rmse_return": 0.0, "directional_accuracy": 0.0},
            "naive_baseline": {"mae_price": 0.0, "rmse_price": 0.0, "mae_return": 0.0, "rmse_return": 0.0, "directional_accuracy": 0.0},
            "per_exchange": {},
        }
        return predictions_df, latest_forecasts_df, metrics_summary

    def _calc_metrics(sub: pd.DataFrame) -> Dict[str, Any]:
        return {
            "test_samples": int(len(sub)),
            "model": {
                "mae_price": round(float(mean_absolute_error(sub["next_close"], sub["pred_close"])), 4),
                "rmse_price": round(float(root_mean_squared_error(sub["next_close"], sub["pred_close"])), 4),
                "mae_return": round(float(mean_absolute_error(sub["next_return"], sub["pred_return"])), 6),
                "rmse_return": round(float(root_mean_squared_error(sub["next_return"], sub["pred_return"])), 6),
                "directional_accuracy": round(_directional_accuracy(sub["next_return"].to_numpy(), sub["pred_return"].to_numpy()), 4),
            },
            "naive_baseline": {
                "mae_price": round(float(mean_absolute_error(sub["next_close"], sub["naive_pred_close"])), 4),
                "rmse_price": round(float(root_mean_squared_error(sub["next_close"], sub["naive_pred_close"])), 4),
                "mae_return": round(float(mean_absolute_error(sub["next_return"], sub["naive_pred_return"])), 6),
                "rmse_return": round(float(root_mean_squared_error(sub["next_return"], sub["naive_pred_return"])), 6),
                "directional_accuracy": round(_directional_accuracy(sub["next_return"].to_numpy(), sub["naive_dir_proxy"].to_numpy()), 4),
            },
        }

    metrics_summary = _calc_metrics(predictions_df)
    metrics_summary["per_exchange"] = {
        ex: _calc_metrics(ex_df) for ex, ex_df in predictions_df.groupby("exchange")
    }
    return predictions_df, latest_forecasts_df, metrics_summary
