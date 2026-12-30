"""Unit tests for domain SentencePiece Unigram tokenizer training and inference compatibility."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from manuka_domain.config import DomainType
from manuka_domain.inference import GenerationConfig, ManukaDomainGenerator, SentencePieceTokenizer
from manuka_domain.ingest import save_documents_jsonl
from manuka_domain.rag import Document
from manuka_domain.train_lora import train_lora
from manuka_domain.train_tokenizer import (
    DOMAIN_SPECIAL_TOKENS,
    extract_corpus_lines,
    train_sentencepiece_tokenizer,
)


def _create_sample_files(tmp_path: Path) -> list[Path]:
    rag_path = tmp_path / "rag_corpus.jsonl"
    save_documents_jsonl(
        [
            Document(
                doc_id="fin-1",
                title="[DART] 삼성전자 분기보고서",
                content="영업이익 성장과 매출채권 회전일수 변동을 함께 점검한다.",
                source="OpenDART",
                domain=DomainType.FINANCE.value,
            ),
            Document(
                doc_id="osint-1",
                title="통일부 공개 브리핑",
                content="접경지역 물가 및 공개 무역통계 추이를 교차 검증한다.",
                source="통일부 보도자료",
                domain=DomainType.OSINT.value,
                admiralty_code="A2",
            ),
        ],
        rag_path,
    )

    sft_path = tmp_path / "sft_sample.jsonl"
    sft_records = [
        {
            "domain": "finance",
            "context": "[BOK ECOS] 한국은행 기준금리 연 3.00% 동결",
            "instruction": "금리 동결의 채권 및 성장주 시사점을 요약해 줘.",
            "response": "할인율 부담과 환율 변동성 확대 리스크를 점검해야 합니다.",
        },
        {
            "domain": "osint",
            "context": "[MarineTraffic OSINT | NATO:B2] 항만 대기 선박 38% 증가",
            "instruction": "항만 대기 선박 증가 원인을 ACH 프레임워크로 평가해 줘.",
            "response": "기상 특보 부재를 고려해 통관 지연 가설을 우선 검토합니다.",
        },
    ]
    sft_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sft_records) + "\n",
        encoding="utf-8",
    )

    txt_path = tmp_path / "extra.txt"
    txt_path.write_text(
        "금융위원회 스트레스 DSR 정책 발표\n외교부 한-아세안 해양안보 협의체 결과\n",
        encoding="utf-8",
    )
    return [rag_path, sft_path, txt_path]


def test_extract_corpus_lines_supports_rag_sft_and_txt(tmp_path: Path) -> None:
    paths = _create_sample_files(tmp_path)
    lines = extract_corpus_lines(paths)

    assert len(lines) == 6
    assert any("<|domain:finance|>" in line for line in lines)
    assert any("<|domain:osint|>" in line for line in lines)
    assert any("<|context|>" in line and "<|assistant|>" in line for line in lines)


def test_train_sentencepiece_tokenizer_and_roundtrip_with_lora_and_generator(tmp_path: Path) -> None:
    pytest.importorskip("sentencepiece")

    paths = _create_sample_files(tmp_path)
    out_dir = tmp_path / "tokenizer"

    report = train_sentencepiece_tokenizer(
        input_paths=paths,
        output_dir=out_dir,
        model_prefix="test_manuka_spm",
        vocab_size=320,
        hard_vocab_limit=False,
    )

    model_file = Path(report.model_path)
    vocab_file = Path(report.vocab_path)
    assert model_file.is_file()
    assert vocab_file.is_file()
    assert report.atomic_check_passed is True
    assert report.special_token_ids["<sep>"] == 2

    tok = SentencePieceTokenizer(model_file)
    assert tok.pad_id == 0
    assert tok.bos_id == 1
    assert tok.sep_id == 2
    assert tok.eos_id == 3
    assert tok.unk_id == 4

    for sym in DOMAIN_SPECIAL_TOKENS:
        sym_id = report.special_token_ids[sym]
        assert sym_id != tok.unk_id
        encoded = tok.encode(f"{sym} 테스트")
        assert sym_id in encoded

    # End-to-end check: train LoRA with the newly trained SentencePiece model and run KV-Cache inference
    adapter_path = train_lora(
        data_path=paths[1],
        output_dir=tmp_path / "adapters",
        domain="finance",
        spm_path=str(model_file),
        epochs=1,
        batch_size=2,
        rank=4,
        max_len=128,
    )
    assert adapter_path.is_file()

    gen = ManukaDomainGenerator.from_paths(
        adapter_path=adapter_path,
        spm_path=model_file,
        device="cpu",
        merge_adapter=True,
    )
    assert gen.tokenizer.name == "sentencepiece:test_manuka_spm.model"
    res = gen.generate("<|domain:finance|> <|user|> 기준금리 동결 영향", GenerationConfig(max_new_tokens=8, seed=42))
    assert res.token_count > 0
