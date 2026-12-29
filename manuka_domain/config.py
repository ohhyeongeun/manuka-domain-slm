"""Configuration dataclasses for Manuka Domain SLM."""

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Dict, List


class DomainType(str, Enum):
    FINANCE = "finance"
    OSINT = "osint"


@dataclass
class ModelConfig:
    """Architecture config compatible with Manuka GPTScratch, upgraded for GQA & 2048 ctx."""

    vocab_size: int = 32000
    d_model: int = 640
    n_layers: int = 12
    n_heads: int = 10
    n_kv_heads: int = 2
    d_ff: int = 1792
    max_seq_len: int = 2048
    rope_theta: float = 1_000_000.0
    rope_scaling_factor: float = 1.0
    dropout: float = 0.08
    norm_eps: float = 1e-6
    pad_token_id: int = 0
    bos_token_id: int = 1
    sep_token_id: int = 2
    eos_token_id: int = 3
    unk_token_id: int = 4

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "ModelConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    @classmethod
    def manuka_0611_compat(cls) -> "ModelConfig":
        """Matches Chika1472/manuka-chat 0611 (81.4M) exact dimensions."""
        return cls(
            vocab_size=32000,
            d_model=640,
            n_layers=12,
            n_heads=10,
            n_kv_heads=10,
            d_ff=1792,
            max_seq_len=512,
            rope_theta=1_000_000.0,
        )


@dataclass
class LoRAConfig:
    """Low-Rank Adaptation hyperparameters for domain specialization."""

    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.05
    target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "out_proj", "w1", "w2", "w3"]
    )
    domain: str = DomainType.FINANCE.value

    @property
    def scaling(self) -> float:
        return self.alpha / self.rank
