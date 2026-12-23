"""Configuration and ticker universe for TZURONI LTD. / CrowdWisdomTrading pipeline."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
SNAPSHOT_DIR = DATA_DIR / "snapshots"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
ASSETS_DIR = ROOT_DIR / "assets"
DOCS_DIR = ROOT_DIR / "docs"


@dataclass(frozen=True)
class TickerSpec:
    ticker: str
    asset_name: str
    exchange: str
    keywords: List[str]


HKEX_TICKERS: List[TickerSpec] = [
    TickerSpec("0700.HK", "Tencent Holdings", "HKEX", ["Tencent", "0700.HK", "0700", "腾讯"]),
    TickerSpec("9988.HK", "Alibaba Group", "HKEX", ["Alibaba", "BABA", "9988.HK", "9988", "阿里巴巴"]),
    TickerSpec("3690.HK", "Meituan", "HKEX", ["Meituan", "3690.HK", "3690", "美团"]),
    TickerSpec("1211.HK", "BYD Company", "HKEX", ["BYD", "1211.HK", "1211", "比亚迪"]),
    TickerSpec("0005.HK", "HSBC Holdings", "HKEX", ["HSBC", "0005.HK", "0005", "匯豐"]),
]

KRX_TICKERS: List[TickerSpec] = [
    TickerSpec("005930.KS", "Samsung Electronics", "KRX", ["Samsung Electronics", "Samsung", "005930", "삼성전자"]),
    TickerSpec("000660.KS", "SK Hynix", "KRX", ["SK Hynix", "Hynix", "000660", "SK하이닉스"]),
    TickerSpec("035420.KS", "NAVER Corp", "KRX", ["NAVER", "035420", "네이버"]),
    TickerSpec("035720.KS", "Kakao Corp", "KRX", ["Kakao", "035720", "카카오"]),
    TickerSpec("005380.KS", "Hyundai Motor", "KRX", ["Hyundai Motor", "Hyundai", "005380", "현대차"]),
]

ALL_TICKERS: List[TickerSpec] = HKEX_TICKERS + KRX_TICKERS
TICKER_MAP: Dict[str, TickerSpec] = {t.ticker: t for t in ALL_TICKERS}

# Default Apify Actor IDs (configurable via APIFY_ACTOR_IDS env var)
DEFAULT_APIFY_ACTOR_IDS: Dict[str, str] = {
    "hk_telegram": "tri_angle/telegram-scraper",
    "hk_forum": "apify/cheerio-scraper",      # LIHKG / AAStocks discussion boards
    "kr_naver": "apify/cheerio-scraper",      # Naver Finance discussion boards
    "kr_telegram": "tri_angle/telegram-scraper",
}

EXCHANGE_SOCIAL_SOURCES: Dict[str, List[Dict[str, str]]] = {
    "HKEX": [
        {"source_key": "hk_telegram", "source_name": "Telegram HK Finance", "source_type": "social_chat"},
        {"source_key": "hk_forum", "source_name": "LIHKG / AAStocks", "source_type": "retail_forum"},
    ],
    "KRX": [
        {"source_key": "kr_naver", "source_name": "Naver Finance Board", "source_type": "retail_forum"},
        {"source_key": "kr_telegram", "source_name": "Telegram KR Equities", "source_type": "social_chat"},
    ],
}


@dataclass
class PipelineConfig:
    lookback_days: int = int(os.getenv("LOOKBACK_DAYS", "10"))
    apify_token: str = os.getenv("APIFY_TOKEN", "")
    exa_api_key: str = os.getenv("EXA_API_KEY", "")
    use_snapshot_fallback: bool = os.getenv("USE_SNAPSHOT_FALLBACK", "true").lower() in ("1", "true", "yes")
    apify_actor_ids: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        merged = dict(DEFAULT_APIFY_ACTOR_IDS)
        raw_actors = os.getenv("APIFY_ACTOR_IDS", "").strip()
        if raw_actors:
            try:
                parsed = json.loads(raw_actors)
                if isinstance(parsed, dict):
                    merged.update({str(k): str(v) for k, v in parsed.items()})
            except json.JSONDecodeError:
                pass
        if self.apify_actor_ids:
            merged.update(self.apify_actor_ids)
        self.apify_actor_ids = merged


def ensure_directories() -> None:
    """Create output directories if they do not exist."""
    for d in (DATA_DIR, SNAPSHOT_DIR, ARTIFACTS_DIR, ASSETS_DIR, DOCS_DIR):
        d.mkdir(parents=True, exist_ok=True)
