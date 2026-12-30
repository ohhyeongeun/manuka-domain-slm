"""Unit tests for automated LoRA SFT dataset builder from RAG corpora."""

from __future__ import annotations

import json
from pathlib import Path

from manuka_domain.config import DomainType
from manuka_domain.dataset_builder import SFTDatasetBuilder, build_sft_dataset
from manuka_domain.domains import FinanceProtocol, OSINTProtocol
from manuka_domain.ingest import save_documents_jsonl
from manuka_domain.rag import Document
from manuka_domain.train_lora import DomainSFTDataset, SimpleByteTokenizer, train_lora


def _sample_corpus_docs() -> list[Document]:
    return [
        Document(
            doc_id="dart-2026120100001",
            title="[DART] 삼성전자 - 분기보고서 (2026.09)",
            content="삼성전자 공시 '분기보고서 (2026.09)' (접수일: 20261201, 제출인: 삼성전자).",
            source="OpenDART",
            domain=DomainType.FINANCE.value,
            metadata={"url": "https://dart.fss.or.kr/dsaf001/main.do?rcpNo=2026120100001"},
        ),
        Document(
            doc_id="ecos-722y001-202611",
            title="[BOK ECOS] 한국은행 기준금리 (202611)",
            content="한국은행 기준금리 최신치(202611)는 2.75% (직전 202610: 3.00%)입니다.",
            source="BOK ECOS",
            domain=DomainType.FINANCE.value,
        ),
        Document(
            doc_id="fsc-001",
            title="스트레스 DSR 3단계 시행 안내",
            content="금융위원회는 가계부채 관리를 위해 스트레스 DSR 적용 범위를 확대한다.",
            source="금융위원회 보도자료",
            domain=DomainType.FINANCE.value,
        ),
        Document(
            doc_id="bok-001",
            title="2026년 12월 금융시장 동향",
            content="한국은행은 국고채 금리 변동성과 가계대출 증가세 둔화를 발표했다.",
            source="한국은행 금융시장 동향",
            domain=DomainType.FINANCE.value,
        ),
        Document(
            doc_id="mou-001",
            title="2026년 4분기 북한 경제·사회 동향 브리핑",
            content="통일부는 접경지역 물가 및 비공식 시장 동향을 공개 자료 기준으로 정리했다.",
            source="통일부 보도자료",
            domain=DomainType.OSINT.value,
            admiralty_code="A2",
        ),
        Document(
            doc_id="mofa-001",
            title="한-아세안 해양안보 협의체 결과 발표",
            content="외교부는 동남아 해상 교통로 안전 및 다자 공조 강화 방안을 발표했다.",
            source="외교부 보도자료",
            domain=DomainType.OSINT.value,
            admiralty_code="A2",
        ),
        Document(
            doc_id="too-short",
            title="짧은 문서",
            content="너무 짧음",
            source="금융위원회 보도자료",
            domain=DomainType.FINANCE.value,
        ),
    ]


def test_builder_generates_finance_and_osint_protocol_records() -> None:
    docs = _sample_corpus_docs()
    builder = SFTDatasetBuilder(min_content_chars=15, include_cross_doc=True)
    records, report = builder.build_records(docs)

    assert report.skipped_count == 1
    # 4 finance singles + 2 finance cross + 2 osint singles + 1 osint cross = 9
    assert report.total_records == 9
    assert report.counts_by_domain[DomainType.FINANCE.value] == 6
    assert report.counts_by_domain[DomainType.OSINT.value] == 3

    fin_recs = [r for r in records if r.domain == DomainType.FINANCE.value]
    osint_recs = [r for r in records if r.domain == DomainType.OSINT.value]

    for rec in fin_recs:
        assert FinanceProtocol.DISCLAIMER in rec.response
        assert "### [금융 브리핑]" in rec.response
        assert rec.instruction and rec.context

    for rec in osint_recs:
        assert OSINTProtocol.DISCLAIMER in rec.response
        assert "### [OSINT 브리핑]" in rec.response
        assert "NATO A2" in rec.response
        assert "경쟁 가설 분석 (ACH Matrix)" in rec.response


def test_builder_domain_filter_and_deduplication() -> None:
    docs = _sample_corpus_docs()
    # Duplicate first document to verify deduplication
    duplicated = docs + [docs[0]]

    builder = SFTDatasetBuilder(min_content_chars=15, include_cross_doc=False)
    fin_recs, report = builder.build_records(duplicated, domain_filter=DomainType.FINANCE.value)

    assert report.counts_by_domain == {DomainType.FINANCE.value: 4}
    assert len(fin_recs) == 4
    assert all(r.domain == DomainType.FINANCE.value for r in fin_recs)


def test_build_sft_dataset_roundtrip_into_train_lora(tmp_path: Path) -> None:
    corpus_path = tmp_path / "rag_corpus.jsonl"
    out_dir = tmp_path / "sft"
    save_documents_jsonl(_sample_corpus_docs(), corpus_path)

    report = build_sft_dataset(
        corpus_path=corpus_path,
        output_dir=out_dir,
        domain="finance",
        val_ratio=0.2,
        seed=42,
    )

    all_file = out_dir / "sft_finance.jsonl"
    train_file = out_dir / "sft_finance_train.jsonl"
    val_file = out_dir / "sft_finance_val.jsonl"

    assert all_file.is_file()
    assert train_file.is_file()
    assert val_file.is_file()
    assert report.train_count + report.val_count == report.total_records
    assert report.val_count >= 1

    # Verify generated JSONL loads cleanly into DomainSFTDataset and runs train_lora
    ds = DomainSFTDataset(train_file, SimpleByteTokenizer(), max_len=128)
    assert len(ds) == report.train_count

    first_row = json.loads(train_file.read_text(encoding="utf-8").splitlines()[0])
    assert {"domain", "context", "instruction", "response"}.issubset(first_row.keys())

    adapter_path = train_lora(
        data_path=train_file,
        output_dir=tmp_path / "adapters",
        domain="finance",
        epochs=1,
        batch_size=2,
        rank=4,
        max_len=128,
    )
    assert adapter_path.is_file()
