"""Automated LoRA SFT dataset builder from collected Finance & OSINT RAG corpora.

Transforms ``data/rag_corpus.jsonl`` documents (OpenDART, BOK ECOS, FSC, BOK,
MOU, MOFA, and global OSINT feeds) into structured ``FinanceProtocol`` and
``OSINTProtocol`` JSONL training records directly consumable by
``manuka_domain.train_lora`` and ``manuka_domain.train_qlora_hf``.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .config import DomainType
from .domains import FinanceProtocol, OSINTProtocol, evaluate_admiralty_code
from .ingest import load_documents_jsonl
from .rag import Document


@dataclass(frozen=True)
class SFTRecord:
    """Single instruction-tuning record compatible with train_lora & train_qlora_hf."""

    domain: str
    context: str
    instruction: str
    response: str
    source: str = ""
    doc_id: str = ""
    template_id: str = "single"

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)


@dataclass
class DatasetBuildReport:
    """Summary statistics from an SFT dataset build run."""

    total_input_docs: int
    total_records: int
    skipped_count: int = 0
    counts_by_domain: Dict[str, int] = field(default_factory=dict)
    counts_by_source: Dict[str, int] = field(default_factory=dict)
    train_count: int = 0
    val_count: int = 0


def _safe_admiralty_code(code: str, default: str = "B2") -> str:
    candidate = (code or "").strip().upper()
    if candidate:
        try:
            return evaluate_admiralty_code(candidate).code
        except ValueError:
            pass
    return default


def _finance_instruction_and_risks(doc: Document) -> Tuple[str, List[str]]:
    src = doc.source
    if "DART" in src.upper():
        instruction = f"'{doc.title}' 공시의 핵심 내용과 투자자 관점의 점검 리스크를 브리핑해 줘."
        risks = [
            "단일 공시 외 정기보고서의 현금흐름(OCF)·부채비율·우발채무 교차 점검 필요",
            "공시 정정 또는 후속 세부 공시 발표 여부에 따른 변동성 유의",
        ]
    elif "ECOS" in src.upper():
        instruction = f"'{doc.title}' 거시지표 추이를 요약하고 국내 금융시장 파급 리스크를 정리해 줘."
        risks = [
            "물가·환율·대외 금리차 변화에 따른 통화정책 경로 변동 리스크",
            "단일 시계열 외 고용·수출·신용 스프레드 등 보조 지표와 교차 확인 필요",
        ]
    elif "금융위원회" in src:
        instruction = f"금융위원회 공개 자료 '{doc.title}'의 핵심 정책 방향과 금융권 영향 요인을 요약해 줘."
        risks = [
            "시행령·감독규정 확정 과정 및 단계별 적용 시점에 따른 규제 강도 변화",
            "금융업권별 건전성·유동성 규제 대응 비용 및 시장 수급 영향 점검 필요",
        ]
    elif "한국은행" in src:
        instruction = f"한국은행 공개 자료 '{doc.title}'의 핵심 요지와 채권·외환·주식 시장 시사점을 브리핑해 줘."
        risks = [
            "대내외 성장·물가 전망치 수정 시 시장 기대 금리 재조정 가능성",
            "원/달러 환율 및 외국인 자금 유출입 변동성 확대 유의",
        ]
    else:
        instruction = f"'{doc.title}' 금융 자료의 핵심 지표와 주요 리스크 요인을 브리핑해 줘."
        risks = [
            "단일 출처 편향 주의 — DART·BOK ECOS 등 1차 공식 원문 교차 검증 권장",
        ]
    return instruction, risks


def _osint_instruction_and_hypotheses(doc: Document, rating_code: str) -> Tuple[str, List[Dict[str, str]]]:
    src = doc.source
    if "통일부" in src:
        instruction = f"통일부 공개 자료 '{doc.title}'를 바탕으로 한반도 정세 시사점을 ACH 프레임워크로 평가해 줘."
        hypotheses = [
            {
                "name": "H1: 공식 동향 반영 및 정책 기조 지속",
                "supporting": f"[{src} | NATO:{rating_code}] {doc.content}",
                "contradicting": "단일 부처 발표만으로 비공개 내부 변수까지 단정하기 어려움",
                "assessment": "유력 가설 (공개 통계·위성/무역 자료 교차검증 필요)",
            },
            {
                "name": "H2: 단기적·국지적 변동 또는 대외 메시지용 발표",
                "supporting": "단기 시점 관측치의 계절성 및 대외 발신 맥락 가능성",
                "contradicting": f"공식 기관({src})의 반복 모니터링 결과와 일부 상충",
                "assessment": "보조 가설 (후속 보도자료 추적 필요)",
            },
        ]
    elif "외교부" in src:
        instruction = f"외교부 공개 자료 '{doc.title}'의 지정학·외교적 함의를 NATO 출처 등급과 ACH 매트릭스로 분석해 줘."
        hypotheses = [
            {
                "name": "H1: 양자·다자 외교 협력 및 안보 공조 강화 신호",
                "supporting": f"[{src} | NATO:{rating_code}] {doc.content}",
                "contradicting": "실제 이행 일정·예산 및 상대국 내부 정치 변수 미확정",
                "assessment": "유력 가설 (상대국 공식 발표 교차 확인 권장)",
            },
            {
                "name": "H2: 원론적 외교 수사 및 현상 유지",
                "supporting": "구체적 구속력 있는 합의 조항 미확인",
                "contradicting": "공식 보도자료 배포를 통한 정책 우선순위 명시",
                "assessment": "보조 가설",
            },
        ]
    else:
        instruction = f"공개 출처 '{doc.title}'의 핵심 사실을 NATO 등급과 ACH 경쟁가설분석으로 브리핑해 줘."
        hypotheses = [
            {
                "name": "H1: 보고된 공개 징후의 구조적 추세화",
                "supporting": f"[{src} | NATO:{rating_code}] {doc.content}",
                "contradicting": "단일 공개 피드 시점의 관측 편향 및 후속 검증 부재",
                "assessment": "유력 가설 (추가 독립 출처 교차검증 필요)",
            },
            {
                "name": "H2: 일시적 노이즈 또는 국지적 이벤트",
                "supporting": "타 지역·타 출처에서의 동반 이상 징후 미확인",
                "contradicting": f"신뢰 출처({src})에서 주요 이슈로 포착됨",
                "assessment": "보조 가설",
            },
        ]
    return instruction, hypotheses


class SFTDatasetBuilder:
    """Builds deduplicated, protocol-compliant LoRA SFT records from RAG documents."""

    def __init__(
        self,
        min_content_chars: int = 15,
        include_cross_doc: bool = True,
    ) -> None:
        self.min_content_chars = min_content_chars
        self.include_cross_doc = include_cross_doc

    def _build_single_record(self, doc: Document) -> Optional[SFTRecord]:
        content = (doc.content or "").strip()
        title = (doc.title or "").strip()
        if not title or len(content) < self.min_content_chars:
            return None

        if doc.domain == DomainType.FINANCE.value:
            context = f"[{doc.source}] {title}: {content}"
            instruction, risks = _finance_instruction_and_risks(doc)
            url_note = f" ({doc.metadata['url']})" if doc.metadata.get("url") else ""
            response = FinanceProtocol.format_briefing(
                headline=title,
                key_metrics=[content],
                risks=risks,
                sources=[f"{doc.source}{url_note}"],
            )
            return SFTRecord(
                domain=DomainType.FINANCE.value,
                context=context,
                instruction=instruction,
                response=response,
                source=doc.source,
                doc_id=doc.doc_id,
                template_id="single_finance",
            )

        if doc.domain == DomainType.OSINT.value:
            code = _safe_admiralty_code(doc.admiralty_code, default="B2")
            context = f"[{doc.source} | NATO:{code}] {title}: {content}"
            instruction, hypotheses = _osint_instruction_and_hypotheses(doc, code)
            url_note = f" ({doc.metadata['url']})" if doc.metadata.get("url") else ""
            response = OSINTProtocol.format_briefing(
                topic=title,
                admiralty_code=code,
                hypotheses=hypotheses,
                evidence=[f"[{doc.source}] {title}{url_note}"],
            )
            return SFTRecord(
                domain=DomainType.OSINT.value,
                context=context,
                instruction=instruction,
                response=response,
                source=doc.source,
                doc_id=doc.doc_id,
                template_id="single_osint",
            )

        return None

    def _build_cross_doc_records(self, docs: Sequence[Document]) -> List[SFTRecord]:
        """Pair consecutive same-domain documents from distinct sources for cross-verification SFT."""
        by_domain: Dict[str, List[Document]] = {
            DomainType.FINANCE.value: [],
            DomainType.OSINT.value: [],
        }
        for doc in docs:
            if doc.domain in by_domain and len((doc.content or "").strip()) >= self.min_content_chars:
                by_domain[doc.domain].append(doc)

        cross_records: List[SFTRecord] = []
        for domain, domain_docs in by_domain.items():
            # Pair documents sequentially (0-1, 2-3, ...) preferring distinct sources when available
            idx = 0
            while idx + 1 < len(domain_docs):
                d1, d2 = domain_docs[idx], domain_docs[idx + 1]
                idx += 2
                pair_id = f"{d1.doc_id}+{d2.doc_id}"
                if domain == DomainType.FINANCE.value:
                    context = (
                        f"[{d1.source}] {d1.title}: {d1.content}\n"
                        f"[{d2.source}] {d2.title}: {d2.content}"
                    )
                    instruction = (
                        f"'{d1.title}'와 '{d2.title}' 두 금융 자료를 교차 비교해 "
                        "핵심 시사점과 복합 리스크를 브리핑해 줘."
                    )
                    response = FinanceProtocol.format_briefing(
                        headline=f"교차 분석: {d1.title} × {d2.title}",
                        key_metrics=[
                            f"[{d1.source}] {d1.content}",
                            f"[{d2.source}] {d2.content}",
                        ],
                        risks=[
                            "정책·거시 변수와 개별 공시 간 시차(Lag) 및 상호작용 점검 필요",
                            "시장 금리·환율 변동성 확대 시 복합 리스크 전이 가능성 유의",
                        ],
                        sources=[f"{d1.source}: {d1.title}", f"{d2.source}: {d2.title}"],
                    )
                    cross_records.append(
                        SFTRecord(
                            domain=domain,
                            context=context,
                            instruction=instruction,
                            response=response,
                            source=f"{d1.source}+{d2.source}",
                            doc_id=pair_id,
                            template_id="cross_finance",
                        )
                    )
                else:
                    c1 = _safe_admiralty_code(d1.admiralty_code, default="B2")
                    c2 = _safe_admiralty_code(d2.admiralty_code, default="B2")
                    # Use conservative combined rating (worse letter / higher number)
                    combined_code = f"{max(c1[0], c2[0])}{max(c1[1], c2[1])}"
                    context = (
                        f"[{d1.source} | NATO:{c1}] {d1.title}: {d1.content}\n"
                        f"[{d2.source} | NATO:{c2}] {d2.title}: {d2.content}"
                    )
                    instruction = (
                        f"'{d1.title}'({d1.source})와 '{d2.title}'({d2.source}) 두 공개 출처를 "
                        "교차 검증해 ACH 가설 매트릭스로 브리핑해 줘."
                    )
                    response = OSINTProtocol.format_briefing(
                        topic=f"교차 검증: {d1.title} × {d2.title}",
                        admiralty_code=combined_code,
                        hypotheses=[
                            {
                                "name": "H1: 복수 공개 출처 간 정합적 추세 확인",
                                "supporting": f"[{d1.source}] {d1.content} / [{d2.source}] {d2.content}",
                                "contradicting": "출처별 관측 시점·범위 차이에 따른 해석 한계",
                                "assessment": "유력 가설 (복수 출처 부분 교차 확인)",
                            },
                            {
                                "name": "H2: 독립적 개별 사안의 우연적 동시 발생",
                                "supporting": "직접적 인과 고리를 입증하는 1차 공식 문서 미확인",
                                "contradicting": "동일 권역·시기 내 연관 신호 동시 포착",
                                "assessment": "보조 가설",
                            },
                        ],
                        evidence=[
                            f"[{d1.source} | NATO:{c1}] {d1.title}",
                            f"[{d2.source} | NATO:{c2}] {d2.title}",
                        ],
                    )
                    cross_records.append(
                        SFTRecord(
                            domain=domain,
                            context=context,
                            instruction=instruction,
                            response=response,
                            source=f"{d1.source}+{d2.source}",
                            doc_id=pair_id,
                            template_id="cross_osint",
                        )
                    )
        return cross_records

    def build_records(
        self,
        docs: Sequence[Document],
        domain_filter: Optional[str] = None,
    ) -> Tuple[List[SFTRecord], DatasetBuildReport]:
        filtered_docs = [
            d for d in docs if domain_filter in (None, "", "all") or d.domain == domain_filter
        ]

        records: List[SFTRecord] = []
        seen_keys = set()
        skipped = 0

        for doc in filtered_docs:
            rec = self._build_single_record(doc)
            if rec is None:
                skipped += 1
                continue
            key = (rec.domain, rec.doc_id, rec.template_id)
            if key not in seen_keys:
                seen_keys.add(key)
                records.append(rec)

        if self.include_cross_doc:
            for rec in self._build_cross_doc_records(filtered_docs):
                key = (rec.domain, rec.doc_id, rec.template_id)
                if key not in seen_keys:
                    seen_keys.add(key)
                    records.append(rec)

        counts_by_domain: Dict[str, int] = {}
        counts_by_source: Dict[str, int] = {}
        for rec in records:
            counts_by_domain[rec.domain] = counts_by_domain.get(rec.domain, 0) + 1
            counts_by_source[rec.source] = counts_by_source.get(rec.source, 0) + 1

        report = DatasetBuildReport(
            total_input_docs=len(filtered_docs),
            total_records=len(records),
            skipped_count=skipped,
            counts_by_domain=counts_by_domain,
            counts_by_source=counts_by_source,
        )
        return records, report


def save_sft_jsonl(records: Iterable[SFTRecord], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def split_records(
    records: Sequence[SFTRecord],
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[SFTRecord], List[SFTRecord]]:
    items = list(records)
    rng = random.Random(seed)
    rng.shuffle(items)
    if val_ratio <= 0.0 or len(items) < 2:
        return items, []
    val_count = max(1, int(round(len(items) * min(val_ratio, 0.5))))
    if val_count >= len(items):
        val_count = len(items) - 1
    return items[:-val_count], items[-val_count:]


def build_sft_dataset(
    corpus_path: Path,
    output_dir: Path,
    domain: str = "all",
    val_ratio: float = 0.1,
    seed: int = 42,
    min_content_chars: int = 15,
    include_cross_doc: bool = True,
) -> DatasetBuildReport:
    """End-to-end helper: load RAG JSONL corpus, synthesize SFT records, and save splits."""
    docs = load_documents_jsonl(corpus_path)
    builder = SFTDatasetBuilder(
        min_content_chars=min_content_chars,
        include_cross_doc=include_cross_doc,
    )
    records, report = builder.build_records(docs, domain_filter=domain)

    suffix = domain if domain in (DomainType.FINANCE.value, DomainType.OSINT.value) else "all"
    save_sft_jsonl(records, output_dir / f"sft_{suffix}.jsonl")

    train_recs, val_recs = split_records(records, val_ratio=val_ratio, seed=seed)
    report.train_count = save_sft_jsonl(train_recs, output_dir / f"sft_{suffix}_train.jsonl")
    if val_recs:
        report.val_count = save_sft_jsonl(val_recs, output_dir / f"sft_{suffix}_val.jsonl")
    else:
        report.val_count = 0
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Finance & OSINT LoRA SFT JSONL datasets from a HybridRAG JSONL corpus."
    )
    parser.add_argument("--corpus", type=Path, default=Path("data/rag_corpus.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/sft"))
    parser.add_argument("--domain", choices=["all", "finance", "osint"], default="all")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-chars", type=int, default=15)
    parser.add_argument("--no-cross-doc", action="store_true")
    args = parser.parse_args()

    report = build_sft_dataset(
        corpus_path=args.corpus,
        output_dir=args.out_dir,
        domain=args.domain,
        val_ratio=args.val_ratio,
        seed=args.seed,
        min_content_chars=args.min_chars,
        include_cross_doc=not args.no_cross_doc,
    )
    print(
        f"Built {report.total_records} SFT records from {report.total_input_docs} docs "
        f"(train={report.train_count}, val={report.val_count}, skipped={report.skipped_count})"
    )
    print(f"By domain: {report.counts_by_domain}")
    print(f"By source: {report.counts_by_source}")


if __name__ == "__main__":
    main()
