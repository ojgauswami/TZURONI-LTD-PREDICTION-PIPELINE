"""Financial sentiment scoring helper using VADER + equity domain lexicon."""

from __future__ import annotations

from functools import lru_cache
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_FINANCE_LEXICON = {
    "bullish": 2.4,
    "breakout": 2.1,
    "upgrade": 2.0,
    "outperform": 1.9,
    "buyback": 1.8,
    "beat": 1.7,
    "surge": 2.0,
    "rally": 1.8,
    "accumulate": 1.5,
    "tailwind": 1.4,
    "bearish": -2.4,
    "downgrade": -2.1,
    "underperform": -1.9,
    "plunge": -2.2,
    "selloff": -2.0,
    "miss": -1.8,
    "headwind": -1.5,
    "short": -1.2,
    "dilution": -1.7,
    "slump": -1.9,
}


@lru_cache(maxsize=1)
def _get_analyzer() -> SentimentIntensityAnalyzer:
    analyzer = SentimentIntensityAnalyzer()
    analyzer.lexicon.update(_FINANCE_LEXICON)
    return analyzer


def score_text_sentiment(text: str) -> float:
    """Return compound sentiment score in [-1.0, 1.0]."""
    if not text or not text.strip():
        return 0.0
    scores = _get_analyzer().polarity_scores(text)
    return float(max(-1.0, min(1.0, scores["compound"])))


def classify_direction(score: float, threshold: float = 0.05) -> str:
    """Map sentiment score to bullish / bearish / neutral."""
    if score >= threshold:
        return "bullish"
    if score <= -threshold:
        return "bearish"
    return "neutral"
