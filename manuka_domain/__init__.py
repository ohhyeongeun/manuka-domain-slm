"""Manuka Domain SLM: Pure-PyTorch Finance & OSINT Domain-Adapted Language Model."""

from .config import DomainType, LoRAConfig, ModelConfig
from .domains import FinanceProtocol, OSINTProtocol, evaluate_admiralty_code
from .ingest import (
    DARTFetcher,
    ECOSFetcher,
    ECOSSeriesSpec,
    IngestionPipeline,
    IngestionReport,
    OSINTRSSFetcher,
    RSSFeedSpec,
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
    "RSSFeedSpec",
    "IngestionPipeline",
    "IngestionReport",
]
