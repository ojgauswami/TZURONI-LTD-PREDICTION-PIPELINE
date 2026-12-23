"""Report generator: sorted exchange tables, PNG charts in assets/, and self-contained docs/report.html."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ASSETS_DIR, DOCS_DIR

DIRECTION_ORDER = {"bullish": 0, "neutral": 1, "bearish": 2}


def sort_ticker_summary(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Sort tickers per exchange by social_mentions (desc), sentiment_score (desc), and direction."""
    df = summary_df.copy()
    df["_dir_rank"] = df["direction"].map(DIRECTION_ORDER).fillna(1)
    df = df.sort_values(
        by=["exchange", "social_mentions", "sentiment_score", "_dir_rank"],
        ascending=[True, False, False, True],
    ).drop(columns=["_dir_rank"])
    return df.reset_index(drop=True)


def _plot_sentiment_overview(sorted_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=140)
    fig.patch.set_facecolor("#ffffff")

    for ax, exchange in zip(axes, ["HKEX", "KRX"]):
        sub = sorted_df[sorted_df["exchange"] == exchange].iloc[::-1]
        colors = [
            "#16a34a" if d == "bullish" else "#dc2626" if d == "bearish" else "#64748b"
            for d in sub["direction"]
        ]
        labels = [f"{r['ticker']}\n({r['social_mentions']} posts)" for _, r in sub.iterrows()]
        ax.barh(labels, sub["engagement_weighted_sentiment"], color=colors, height=0.58, alpha=0.9)
        ax.axvline(0.0, color="#334155", linewidth=0.9, linestyle="--")
        ax.set_xlim(-0.85, 0.85)
        ax.set_title(f"{exchange} — Engagement-Weighted Sentiment", fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel("Sentiment Score (-1 to +1)", fontsize=9)
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        for idx, (_, r) in enumerate(sub.iterrows()):
            val = r["engagement_weighted_sentiment"]
            offset = 0.02 if val >= 0 else -0.02
            ha = "left" if val >= 0 else "right"
            ax.text(val + offset, idx, f"{val:+.2f} [{r['position_signal']}]", va="center", ha=ha, fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_disagreement(sorted_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=140)
    y_pos = np.arange(len(sorted_df))

    for i, (_, r) in enumerate(sorted_df.iterrows()):
        ax.plot(
            [r["retail_sentiment"], r["news_sentiment"]],
            [i, i],
            color="#f59e0b" if r["disagreement_flag"] else "#cbd5e1",
            linewidth=2.5,
            zorder=1,
        )

    ax.scatter(sorted_df["retail_sentiment"], y_pos, color="#2563eb", label="Retail Social (Apify)", s=65, zorder=2)
    ax.scatter(sorted_df["news_sentiment"], y_pos, color="#7c3aed", marker="D", label="News (Exa)", s=55, zorder=2)
    ax.axvline(0.0, color="#475569", linewidth=0.8, linestyle="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{r['ticker']} ({r['exchange']})" for _, r in sorted_df.iterrows()], fontsize=9)
    ax.set_xlim(-0.85, 0.85)
    ax.set_xlabel("Sentiment Score (-1 to +1)")
    ax.set_title("Retail Social vs. Exa News Sentiment & Disagreement Index", fontsize=11.5, fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="x", linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_validation_comparison(metrics_summary: Dict[str, Any], out_path: Path) -> None:
    m = metrics_summary.get("model", {})
    b = metrics_summary.get("naive_baseline", {})

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=140)

    # Return error metrics (bps = * 10000)
    err_labels = ["MAE Return (bps)", "RMSE Return (bps)"]
    model_errs = [m.get("mae_return", 0.0) * 10000, m.get("rmse_return", 0.0) * 10000]
    base_errs = [b.get("mae_return", 0.0) * 10000, b.get("rmse_return", 0.0) * 10000]
    x = np.arange(len(err_labels))
    w = 0.34
    axes[0].bar(x - w / 2, model_errs, width=w, label="Ridge (Sentiment+Tech)", color="#2563eb")
    axes[0].bar(x + w / 2, base_errs, width=w, label="Naive Persistence", color="#94a3b8")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(err_labels)
    axes[0].set_title("Out-of-Sample Return Error (Lower is Better)", fontsize=10.5, fontweight="bold")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    # Directional Accuracy
    acc_vals = [m.get("directional_accuracy", 0.0) * 100, b.get("directional_accuracy", 0.0) * 100]
    axes[1].bar(["Ridge Model", "Naive Persistence"], acc_vals, color=["#16a34a", "#94a3b8"], width=0.45)
    axes[1].axhline(50.0, color="#dc2626", linestyle="--", linewidth=0.9, label="50% Random")
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Directional Accuracy (Higher is Better)", fontsize=10.5, fontweight="bold")
    for idx, val in enumerate(acc_vals):
        axes[1].text(idx, val + 2.5, f"{val:.1f}%", ha="center", fontsize=9.5, fontweight="bold")
    axes[1].legend()
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _img_to_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def generate_reports(
    summary_df: pd.DataFrame,
    latest_forecasts_df: pd.DataFrame,
    metrics_summary: Dict[str, Any],
    manifest: Dict[str, Any],
) -> Dict[str, str]:
    """Generate PNG charts in assets/ and self-contained docs/report.html."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    sorted_df = sort_ticker_summary(summary_df)
    if not latest_forecasts_df.empty:
        sorted_df = sorted_df.merge(
            latest_forecasts_df[["ticker", "predicted_n_plus_1_return", "predicted_n_plus_1_price"]],
            on="ticker",
            how="left",
        )

    chart1 = ASSETS_DIR / "sentiment_overview.png"
    chart2 = ASSETS_DIR / "disagreement_and_signals.png"
    chart3 = ASSETS_DIR / "n_plus_1_validation.png"

    _plot_sentiment_overview(sorted_df, chart1)
    _plot_disagreement(sorted_df, chart2)
    _plot_validation_comparison(metrics_summary, chart3)

    b64_1 = _img_to_base64(chart1)
    b64_2 = _img_to_base64(chart2)
    b64_3 = _img_to_base64(chart3)

    def _build_exchange_table(ex: str) -> str:
        sub = sorted_df[sorted_df["exchange"] == ex]
        rows_html: List[str] = []
        for _, r in sub.iterrows():
            flag = "⚠️ High Divergence" if r["disagreement_flag"] else "Aligned"
            pred_p = f"{r['predicted_n_plus_1_price']:.2f}" if pd.notna(r.get("predicted_n_plus_1_price")) else "N/A"
            pred_r = (
                f"{r['predicted_n_plus_1_return']*100:+.2f}%"
                if pd.notna(r.get("predicted_n_plus_1_return"))
                else "N/A"
            )
            rows_html.append(
                f"<tr>"
                f"<td><strong>{r['ticker']}</strong></td>"
                f"<td>{r['asset_name']}</td>"
                f"<td>{r['current_price']:.2f}</td>"
                f"<td>{r['sentiment_score']:+.3f}</td>"
                f"<td>{r['engagement_weighted_sentiment']:+.3f}</td>"
                f"<td><span class='badge badge-{r['direction']}'>{r['direction']}</span></td>"
                f"<td><strong>{r['position_signal']}</strong></td>"
                f"<td>{r['support_level']:.2f} / {r['resistance_level']:.2f}</td>"
                f"<td>{r['social_mentions']}</td>"
                f"<td>{r['disagreement_index']:.2f} ({flag})</td>"
                f"<td>{pred_p} ({pred_r})</td>"
                f"</tr>"
            )
        return "\n".join(rows_html)

    m = metrics_summary.get("model", {})
    b = metrics_summary.get("naive_baseline", {})
    audit = manifest.get("cutoff_audit", {})

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>TZURONI LTD. / CrowdWisdomTrading — Sentiment & n+1 Report</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; line-height: 1.5; }}
    .container {{ max-width: 1200px; margin: 0 auto; padding: 28px 20px; }}
    h1, h2, h3 {{ color: #0f172a; }}
    .meta {{ color: #475569; font-size: 0.92rem; margin-bottom: 24px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 24px; }}
    .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }}
    .card .label {{ font-size: 0.8rem; text-transform: uppercase; color: #64748b; letter-spacing: 0.04em; }}
    .card .value {{ font-size: 1.45rem; font-weight: 700; margin-top: 4px; }}
    table {{ width: 100%; border-collapse: collapse; background: #ffffff; border-radius: 10px; overflow: hidden; border: 1px solid #e2e8f0; margin-bottom: 28px; font-size: 0.88rem; }}
    th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid #e2e8f0; }}
    th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
    .badge {{ padding: 3px 8px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; text-transform: capitalize; }}
    .badge-bullish {{ background: #dcfce7; color: #166534; }}
    .badge-bearish {{ background: #fee2e2; color: #991b1b; }}
    .badge-neutral {{ background: #e2e8f0; color: #334155; }}
    .chart-box {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; margin-bottom: 24px; }}
    .chart-box img {{ width: 100%; height: auto; display: block; }}
  </style>
</head>
<body>
  <div class="container">
    <h1>TZURONI LTD. / CrowdWisdomTrading — Multi-Market Sentiment &amp; n+1 Forecast</h1>
    <div class="meta">
      Generated (UTC): <strong>{manifest.get("generated_at_utc", "N/A")}</strong> &bull;
      Lookback: <strong>{manifest.get("lookback_days", 10)} days</strong> &bull;
      Social Mode: <strong>{manifest.get("ingestion", {}).get("apify", {}).get("mode", "N/A")}</strong> &bull;
      News Mode: <strong>{manifest.get("ingestion", {}).get("exa", {}).get("mode", "N/A")}</strong> &bull;
      Prices Mode: <strong>{manifest.get("ingestion", {}).get("prices", {}).get("mode", "N/A")}</strong>
    </div>

    <div class="grid">
      <div class="card"><div class="label">OOS Test Samples</div><div class="value">{metrics_summary.get("test_samples", 0)}</div></div>
      <div class="card"><div class="label">Ridge Dir. Accuracy</div><div class="value">{m.get("directional_accuracy", 0.0)*100:.1f}%</div></div>
      <div class="card"><div class="label">Naive Dir. Accuracy</div><div class="value">{b.get("directional_accuracy", 0.0)*100:.1f}%</div></div>
      <div class="card"><div class="label">UTC Leakage Violations</div><div class="value">{audit.get("leakage_violations_detected", 0)}</div></div>
    </div>

    <h2>HKEX (Hong Kong) — Sorted by Mentions, Sentiment &amp; Direction</h2>
    <table>
      <thead>
        <tr>
          <th>Ticker</th><th>Asset</th><th>Price</th><th>Sentiment</th><th>Eng. Weighted</th>
          <th>Direction</th><th>Signal</th><th>Support / Resistance</th><th>Social</th>
          <th>Disagreement</th><th>n+1 Forecast</th>
        </tr>
      </thead>
      <tbody>{_build_exchange_table("HKEX")}</tbody>
    </table>

    <h2>KRX (South Korea) — Sorted by Mentions, Sentiment &amp; Direction</h2>
    <table>
      <thead>
        <tr>
          <th>Ticker</th><th>Asset</th><th>Price</th><th>Sentiment</th><th>Eng. Weighted</th>
          <th>Direction</th><th>Signal</th><th>Support / Resistance</th><th>Social</th>
          <th>Disagreement</th><th>n+1 Forecast</th>
        </tr>
      </thead>
      <tbody>{_build_exchange_table("KRX")}</tbody>
    </table>

    <h2>Visual Summary</h2>
    <div class="chart-box"><img src="data:image/png;base64,{b64_1}" alt="Sentiment Overview" /></div>
    <div class="chart-box"><img src="data:image/png;base64,{b64_2}" alt="Retail vs News Disagreement" /></div>
    <div class="chart-box"><img src="data:image/png;base64,{b64_3}" alt="n+1 Validation vs Naive Baseline" /></div>
  </div>
</body>
</html>
"""

    report_path = DOCS_DIR / "report.html"
    report_path.write_text(html_content, encoding="utf-8")
    index_path = DOCS_DIR / "index.html"
    index_path.write_text(html_content, encoding="utf-8")

    return {
        "report_html": str(report_path),
        "sentiment_chart": str(chart1),
        "disagreement_chart": str(chart2),
        "validation_chart": str(chart3),
    }
