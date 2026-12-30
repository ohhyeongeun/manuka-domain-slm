"""Unit tests for KV-Cache streaming inference, LoRA checkpoint loading, and merge equivalence."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from manuka_domain.config import ModelConfig
from manuka_domain.inference import (
    ByteFallbackTokenizer,
    GenerationConfig,
    ManukaDomainGenerator,
)
from manuka_domain.model import ManukaDomainGPT
from manuka_domain.train_lora import train_lora


def _tiny_model(vocab_size: int = 300, max_seq_len: int = 64) -> ManukaDomainGPT:
    torch.manual_seed(123)
    cfg = ModelConfig(
        vocab_size=vocab_size,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=max_seq_len,
        dropout=0.0,
    )
    return ManukaDomainGPT(cfg)


def test_stream_and_generate_parity_with_seed() -> None:
    model = _tiny_model()
    tok = ByteFallbackTokenizer(vocab_size=300)
    gen = ManukaDomainGenerator(model=model, tokenizer=tok, device="cpu")

    cfg = GenerationConfig(
        max_new_tokens=16,
        min_new_tokens=4,
        temperature=0.8,
        top_k=40,
        top_p=0.9,
        repetition_penalty=1.1,
        no_repeat_ngram_size=3,
        seed=42,
    )

    result = gen.generate("한국은행 기준금리 동결 요약", gen_cfg=cfg)
    streamed = "".join(gen.stream_generate("한국은행 기준금리 동결 요약", gen_cfg=cfg))

    assert result.text == streamed
    assert result.token_count > 0
    assert result.device == "cpu"
    assert result.stop_reason in ("eos", "max_new_tokens", "context_limit")


def test_train_lora_and_load_into_generator_merged_vs_unmerged(tmp_path: Path) -> None:
    sample_jsonl = tmp_path / "mini_finance.jsonl"
    records = [
        {
            "domain": "finance",
            "context": "[BOK ECOS] 기준금리 3.00% 동결",
            "instruction": "금리 동결 영향을 요약해 줘.",
            "response": "할인율 부담과 환율 변동성을 점검해야 합니다.",
        },
        {
            "domain": "finance",
            "context": "[DART] 영업이익 +20%, 매출채권 증가",
            "instruction": "공시 리스크를 알려 줘.",
            "response": "매출채권 회수 기간 증가에 따른 현금흐름 점검이 필요합니다.",
        },
    ]
    sample_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )

    base_dir = tmp_path / "base"
    base_dir.mkdir()
    base_model = _tiny_model(vocab_size=300, max_seq_len=128)
    base_ckpt = base_dir / "model.pt"
    torch.save(base_model.state_dict(), base_ckpt)
    (base_dir / "config.json").write_text(
        json.dumps(base_model.cfg.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    out_dir = tmp_path / "adapters"
    adapter_path = train_lora(
        data_path=sample_jsonl,
        output_dir=out_dir,
        domain="finance",
        base_ckpt=str(base_ckpt),
        epochs=1,
        batch_size=2,
        lr=1e-3,
        rank=4,
        max_len=128,
    )
    assert adapter_path.is_file()

    gen_merged = ManukaDomainGenerator.from_paths(
        base_ckpt=base_ckpt,
        adapter_path=adapter_path,
        device="cpu",
        merge_adapter=True,
    )
    gen_unmerged = ManukaDomainGenerator.from_paths(
        base_ckpt=base_ckpt,
        adapter_path=adapter_path,
        device="cpu",
        merge_adapter=False,
    )

    assert gen_merged.adapter_loaded is True
    assert gen_merged.adapter_merged is True
    assert gen_unmerged.adapter_loaded is True
    assert gen_unmerged.adapter_merged is False

    cfg = GenerationConfig(max_new_tokens=12, temperature=0.0, seed=7)
    res_merged = gen_merged.generate("기준금리 동결 요약", gen_cfg=cfg)
    res_unmerged = gen_unmerged.generate("기준금리 동결 요약", gen_cfg=cfg)

    assert res_merged.text == res_unmerged.text
    assert res_merged.token_count == res_unmerged.token_count


def test_long_prompt_truncates_safely_within_max_seq_len() -> None:
    model = _tiny_model(vocab_size=300, max_seq_len=48)
    tok = ByteFallbackTokenizer(vocab_size=300)
    gen = ManukaDomainGenerator(model=model, tokenizer=tok, device="cpu")

    long_prompt = "동북아 해상 물류 및 거시경제 지표 분석 " * 20
    res = gen.generate(long_prompt, gen_cfg=GenerationConfig(max_new_tokens=10, temperature=0.0))

    assert res.prompt_tokens <= 48
    assert res.token_count <= 10
