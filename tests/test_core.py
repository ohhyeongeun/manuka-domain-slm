"""Unit tests for ManukaDomainGPT, LoRA, HybridRAG, and Finance/OSINT protocols."""

import pytest
import torch

from manuka_domain.config import DomainType, LoRAConfig, ModelConfig
from manuka_domain.domains import FinanceProtocol, OSINTProtocol, evaluate_admiralty_code
from manuka_domain.model import LoRALinear, ManukaDomainGPT, inject_lora, merge_lora
from manuka_domain.rag import Document, HybridRAG


def _tiny_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=256,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=64,
        dropout=0.0,
    )


def test_gqa_forward_and_kv_cache_parity() -> None:
    torch.manual_seed(42)
    model = ManukaDomainGPT(_tiny_cfg()).eval()
    tokens = torch.randint(0, 256, (1, 8))

    with torch.no_grad():
        full_logits, _, _ = model(tokens)
        _, _, caches = model(tokens[:, :5])
        step_logits, _, _ = model(tokens[:, 5:], kv_caches=caches)

    assert full_logits.shape == (1, 8, 256)
    assert torch.allclose(full_logits[:, 5:, :], step_logits, atol=1e-4)


def test_lora_injection_and_merge_equivalence() -> None:
    torch.manual_seed(7)
    model = ManukaDomainGPT(_tiny_cfg()).eval()
    total_before = model.count_parameters()

    inject_lora(model, LoRAConfig(rank=4, alpha=8.0, dropout=0.0, domain="finance"))
    trainable = model.count_parameters(trainable_only=True)
    assert 0 < trainable < total_before

    for module in model.modules():
        if isinstance(module, LoRALinear):
            torch.nn.init.normal_(module.lora_b, std=0.05)

    x = torch.randint(0, 256, (2, 6))
    with torch.no_grad():
        out_lora, _, _ = model(x)
        merge_lora(model)
        out_merged, _, _ = model(x)

    assert torch.allclose(out_lora, out_merged, atol=1e-4)
    assert not any(isinstance(m, LoRALinear) for m in model.modules())


def test_hybrid_rag_domain_filtering_and_prompt() -> None:
    rag = HybridRAG()
    rag.add_documents(
        [
            Document(
                doc_id="fin-1",
                title="한국은행 기준금리 동결",
                content="금융통화위원회는 물가 경로와 가계부채를 고려해 기준금리를 동결했다.",
                source="BOK ECOS",
                domain=DomainType.FINANCE.value,
            ),
            Document(
                doc_id="osint-1",
                title="동북아 해상 물류 AIS 이상 징후",
                content="공개 AIS 항적 데이터에서 특정 항만 대기 선박이 전월 대비 증가했다.",
                source="MarineTraffic OSINT",
                domain=DomainType.OSINT.value,
                admiralty_code="B2",
            ),
        ]
    )

    fin_hits = rag.search("기준금리 물가", domain=DomainType.FINANCE.value)
    assert len(fin_hits) == 1
    assert fin_hits[0][0].doc_id == "fin-1"

    prompt = rag.build_grounded_prompt("항만 대기 선박 증가 원인", domain=DomainType.OSINT)
    assert "<|domain:osint|>" in prompt
    assert "[NATO:B2]" in prompt


def test_protocols_and_admiralty_validation() -> None:
    rating = evaluate_admiralty_code("b2")
    assert rating.code == "B2"
    with pytest.raises(ValueError):
        evaluate_admiralty_code("Z9")

    fin_out = FinanceProtocol.format_briefing(
        headline="반도체 수출 회복",
        key_metrics=["전년 동기 대비 +18%"],
        risks=["환율 변동성 확대"],
        sources=["관세청", "DART"],
    )
    assert "투자 자문이 아닙니다" in fin_out

    osint_out = OSINTProtocol.format_briefing(
        topic="해상 공급망 병목",
        admiralty_code="B2",
        hypotheses=[
            {
                "name": "H1: 기상 악화",
                "supporting": "기상청 태풍 경보",
                "contradicting": "인접 항만 정상 가동",
                "assessment": "부분 지지",
            }
        ],
        evidence=["기상청 공개 특보", "공개 AIS 항적"],
    )
    assert "NATO B2" in osint_out
    assert "비공개·기밀 정보를 포함하지 않습니다" in osint_out
