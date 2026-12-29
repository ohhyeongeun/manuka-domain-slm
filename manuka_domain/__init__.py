"""Manuka Domain SLM: Pure-PyTorch Finance & OSINT Domain-Adapted Language Model."""

from .config import DomainType, LoRAConfig, ModelConfig
from .domains import FinanceProtocol, OSINTProtocol, evaluate_admiralty_code
from .ingest import (
    ALL_DEFAULT_FEEDS,
    DEFAULT_OSINT_FEEDS,
    FEED_PRESETS,
    KOREAN_FINANCE_FEEDS,
    KOREAN_OSINT_FEEDS,
    KOREAN_PUBLIC_FEEDS,
    DARTFetcher,
    ECOSFetcher,
    ECOSSeriesSpec,
    IngestionPipeline,
    IngestionReport,
    OSINTRSSFetcher,
    PublicRSSFetcher,
    RSSFeedSpec,
    get_feed_presets,
)
from .model import LoRALinear, ManukaDomainGPT, inject_lora, merge_lora
from .rag import Document, HybridRAG

__all__ = [
    "DomainType",
    "ModelConfig",
    "LoRAConfig",
    "ManukaDomainGPT",
    "LoRALinear",
    "inject_lora",
    "merge_lora",
    "Document",
    "HybridRAG",
    "FinanceProtocol",
    "OSINTProtocol",
    "evaluate_admiralty_code",
    "DARTFetcher",
    "ECOSFetcher",
    "ECOSSeriesSpec",
    "OSINTRSSFetcher",
    "PublicRSSFetcher",
    "RSSFeedSpec",
    "KOREAN_FINANCE_FEEDS",
    "KOREAN_OSINT_FEEDS",
    "KOREAN_PUBLIC_FEEDS",
    "DEFAULT_OSINT_FEEDS",
    "ALL_DEFAULT_FEEDS",
    "FEED_PRESETS",
    "get_feed_presets",
    "IngestionPipeline",
    "IngestionReport",
]
