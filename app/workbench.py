"""Streamlit Multi-Turn Domain Workbench for Manuka Domain SLM (Finance & OSINT)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import List, Optional, Tuple

import streamlit as st

from manuka_domain.config import DomainType
from manuka_domain.domains import FinanceProtocol, OSINTProtocol, evaluate_admiralty_code
from manuka_domain.inference import GenerationConfig, ManukaDomainGenerator
from manuka_domain.ingest import (
    DARTFetcher,
    ECOSFetcher,
    IngestionPipeline,
    OSINTRSSFetcher,
    get_feed_presets,
)
from manuka_domain.rag import Document, HybridRAG

st.set_page_config(page_title="Manuka Domain Workbench", layout="wide")


def _file_sig(path_str: str) -> Tuple[str, float]:
    if not path_str:
        return ("", 0.0)
    p = Path(path_str)
    if p.is_file():
        return (str(p.resolve()), p.stat().st_mtime)
    return (path_str, 0.0)


@st.cache_resource(show_spinner="ManukaDomainGPT + LoRA 어댑터 로드 중...")
def _load_cached_generator(
    base_sig: Tuple[str, float],
    adapter_sig: Tuple[str, float],
    spm_sig: Tuple[str, float],
    device: str,
    merge_adapter: bool,
) -> ManukaDomainGenerator:
    base_ckpt = base_sig[0] if base_sig[1] > 0 else None
    adapter_path = adapter_sig[0] if adapter_sig[1] > 0 else None
    spm_path = spm_sig[0] if spm_sig[1] > 0 else None
    return ManukaDomainGenerator.from_paths(
        base_ckpt=base_ckpt,
        adapter_path=adapter_path,
        spm_path=spm_path,
        device=device,
        merge_adapter=merge_adapter,
    )


def _load_default_rag() -> HybridRAG:
    rag = HybridRAG()
    corpus_path = Path("data/rag_corpus.jsonl")
    if corpus_path.exists():
        rag.load_jsonl(corpus_path)

    rag.add_documents(
        [
            Document(
                doc_id="fin-dart-01",
                title="DART 분기 공시 체크포인트",
                content="영업이익 성장과 함께 매출채권 회전일수, 현금흐름(OCF), 부채비율 변동을 반드시 교차 점검한다.",
                source="DART 가이드",
                domain=DomainType.FINANCE.value,
            ),
            Document(
                doc_id="fin-ecos-01",
                title="한국은행 기준금리 및 환율 파급",
                content="기준금리 동결 및 원/달러 환율 변동성 확대 구간에서는 고듀레이션 성장주 할인율과 외국인 수급 민감도가 상승한다.",
                source="BOK ECOS",
                domain=DomainType.FINANCE.value,
            ),
            Document(
                doc_id="osint-ais-01",
                title="동북아 해상 AIS 대기 선박 모니터링",
                content="공개 AIS 항적과 기상청 특보를 교차 검증하여 통관·검역 지연 또는 공급망 병목 여부를 ACH 가설로 평가한다.",
                source="MarineTraffic OSINT",
                domain=DomainType.OSINT.value,
                admiralty_code="B2",
            ),
            Document(
                doc_id="osint-viirs-01",
                title="VIIRS 야간조도 및 공개 무역통계 교차검증",
                content="위성 야간조도(NOAA VIIRS)와 관세청 공개 교역 통계를 결합해 비공개 지역의 산업 가동 추이를 추정한다.",
                source="NOAA VIIRS / 관세청",
                domain=DomainType.OSINT.value,
                admiralty_code="B2",
            ),
        ]
    )
    return rag


if "rag" not in st.session_state:
    st.session_state.rag = _load_default_rag()
if "history" not in st.session_state:
    st.session_state.history = []

st.title("Manuka Domain Workbench (Finance · OSINT)")
st.caption("Chika1472/manuka-chat 고도화 · Multi-turn · GQA · LoRA Adapter · KV-Cache Streaming · Hybrid RAG")

with st.sidebar:
    st.header("도메인 & 추론 엔진 설정")
    domain_choice = st.radio(
        "활성 도메인",
        options=[DomainType.FINANCE.value, DomainType.OSINT.value],
        format_func=lambda v: "금융 (Finance / Quant)" if v == "finance" else "국가정보 (OSINT / Geopolitics)",
    )
    active_domain = DomainType(domain_choice)

    base_ckpt_input = st.text_input("Base Checkpoint (model.pt, 선택)", value="model/manuka-model-0611/model.pt")
    adapter_input = st.text_input(
        "LoRA Adapter (.pt, 선택)",
        value=f"checkpoints/adapters/lora_{active_domain.value}.pt",
    )
    spm_input = st.text_input("SentencePiece (.model, 선택)", value="model/manuka-model-0611/spm32k.model")

    base_exists = Path(base_ckpt_input).is_file()
    adapter_exists = Path(adapter_input).is_file()
    spm_exists = Path(spm_input).is_file()
    has_weights = base_exists or adapter_exists

    engine_mode = st.radio(
        "생성 모드",
        options=["kv_cache", "protocol_preview"],
        index=0 if has_weights else 1,
        format_func=lambda m: "KV-Cache 모델 추론 (ManukaDomainGPT + LoRA)" if m == "kv_cache" else "RAG 프로토콜 브리핑 미리보기",
    )

    device_choice = st.selectbox("실행 장치", options=["auto", "cpu", "cuda"], index=0)
    merge_adapter = st.checkbox("LoRA 가중치 병합 추론 (merge_lora)", value=True)

    st.caption(
        f"Base: {'OK' if base_exists else '미감지'} · "
        f"LoRA: {'OK' if adapter_exists else '미감지'} · "
        f"SPM: {'OK' if spm_exists else 'Byte Fallback'}"
    )

    with st.expander("샘플링 파라미터", expanded=False):
        max_new_tokens = st.slider("Max new tokens", min_value=16, max_value=512, value=160, step=16)
        temperature = st.slider("Temperature", min_value=0.0, max_value=1.5, value=0.72, step=0.02)
        top_p = st.slider("Top-p", min_value=0.1, max_value=1.0, value=0.88, step=0.02)
        top_k = st.slider("Top-k", min_value=0, max_value=200, value=60, step=5)
        repetition_penalty = st.slider("Repetition penalty", min_value=1.0, max_value=1.5, value=1.12, step=0.02)
        no_repeat_ngram = st.slider("No-repeat n-gram", min_value=0, max_value=8, value=4, step=1)
        use_seed = st.checkbox("고정 시드 사용", value=False)
        seed_val: Optional[int] = st.number_input("Seed", min_value=0, max_value=2**31 - 1, value=42) if use_seed else None

    generator: Optional[ManukaDomainGenerator] = None
    if engine_mode == "kv_cache":
        try:
            generator = _load_cached_generator(
                _file_sig(base_ckpt_input),
                _file_sig(adapter_input),
                _file_sig(spm_input),
                device_choice,
                merge_adapter,
            )
            info = generator.info()
            st.success(
                f"로드 완료 · {info['parameters']:,} params · "
                f"GQA {info['n_heads']}:{info['n_kv_heads']} · "
                f"ctx {info['max_seq_len']} · {info['device']}"
            )
            if not (info["base_ckpt_loaded"] or info["adapter_loaded"]):
                st.warning("체크포인트 파일이 없어 초기화된 경량 모델로 테스트 추론합니다. `train_lora`로 어댑터를 학습해 주세요.")
        except Exception as err:  # noqa: BLE001
            st.error(f"모델 로드 실패: {err}")

    st.divider()
    st.subheader("자동 수집 파이프라인 (DART · ECOS · 공공 RSS)")
    st.caption(f"현재 적재된 RAG 문서 수: {len(st.session_state.rag.documents)}건")
    rss_preset = st.selectbox(
        "RSS 피드 프리셋",
        options=["all", "kr_public", "kr_finance", "kr_osint", "global_osint"],
        format_func=lambda k: {
            "all": "전체 (국내 공공 + 해외 OSINT)",
            "kr_public": "국내 공공기관 (금융위·한은·통일부·외교부)",
            "kr_finance": "국내 금융 공공 (금융위원회·한국은행)",
            "kr_osint": "국내 외교·통일 (통일부·외교부)",
            "global_osint": "해외 OSINT (UN·ReliefWeb·CSIS)",
        }[k],
    )
    dart_key = st.text_input("DART_API_KEY (선택)", value=os.getenv("DART_API_KEY", ""), type="password")
    ecos_key = st.text_input("ECOS_API_KEY (선택)", value=os.getenv("ECOS_API_KEY", ""), type="password")
    if st.button("공개 피드 수집 및 RAG 자동 적재"):
        pipeline = IngestionPipeline(
            dart=DARTFetcher(api_key=dart_key) if dart_key else None,
            ecos=ECOSFetcher(api_key=ecos_key) if ecos_key else None,
            osint_rss=OSINTRSSFetcher(feeds=get_feed_presets(rss_preset)),
        )
        with st.spinner("DART / ECOS / 공공 RSS 수집 중..."):
            report = pipeline.ingest_into_rag(
                st.session_state.rag,
                save_path=Path("data/rag_corpus.jsonl"),
            )
        st.success(f"신규 {report.added_count}건 적재 완료 ({report.counts_by_source})")
        if report.errors:
            st.warning(f"일부 출처 수집 실패: {report.errors}")

    st.divider()
    st.subheader("RAG 문서 수동 추가")
    new_title = st.text_input("문서 제목")
    new_source = st.text_input("출처 (예: DART, BOK, VIIRS)")
    new_code = st.text_input("NATO 등급 (OSINT 전용, 예: B2)", value="B2" if active_domain == DomainType.OSINT else "")
    new_content = st.text_area("본문 내용", height=100)
    if st.button("지식베이스에 추가"):
        if new_title and new_content:
            if active_domain == DomainType.OSINT and new_code:
                try:
                    evaluate_admiralty_code(new_code)
                except ValueError as err:
                    st.error(str(err))
                    st.stop()
            st.session_state.rag.add_documents(
                [
                    Document(
                        doc_id=f"user-{len(st.session_state.rag.documents) + 1}",
                        title=new_title,
                        content=new_content,
                        source=new_source or "사용자 입력",
                        domain=active_domain.value,
                        admiralty_code=new_code if active_domain == DomainType.OSINT else "",
                    )
                ]
            )
            st.success("RAG 지식베이스에 반영되었습니다.")

    if st.button("대화 초기화"):
        st.session_state.history = []
        st.rerun()

for role, msg in st.session_state.history:
    with st.chat_message(role):
        st.markdown(msg)

user_query = st.chat_input("금융 공시/거시 분석 또는 공개 출처(OSINT) 질의를 입력하세요...")
if user_query:
    st.session_state.history.append(("user", user_query))
    with st.chat_message("user"):
        st.markdown(user_query)

    pairs: List[Tuple[str, str]] = []
    hist = st.session_state.history[:-1]
    for i in range(0, len(hist) - 1, 2):
        pairs.append((hist[i][1], hist[i + 1][1]))

    rag: HybridRAG = st.session_state.rag
    hits = rag.search(user_query, top_k=3, domain=active_domain.value)
    grounded_prompt = rag.build_grounded_prompt(user_query, domain=active_domain, history=pairs)
    disclaimer = FinanceProtocol.DISCLAIMER if active_domain == DomainType.FINANCE else OSINTProtocol.DISCLAIMER

    with st.chat_message("assistant"):
        if engine_mode == "kv_cache" and generator is not None:
            gen_cfg = GenerationConfig(
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram,
                seed=seed_val,
            )
            start_t = time.perf_counter()
            streamed_text = st.write_stream(generator.stream_generate(grounded_prompt, gen_cfg=gen_cfg))
            elapsed = time.perf_counter() - start_t
            generated_str = str(streamed_text or "").strip() or "(생성된 토큰이 없습니다)"
            reply = f"{generated_str}\n\n{disclaimer}"
            st.caption(
                f"KV-Cache · {elapsed:.2f}s · {generator.device} · "
                f"LoRA={'ON' if generator.adapter_loaded else 'OFF'} · "
                f"Tokenizer={generator.tokenizer.name}"
            )
        else:
            if active_domain == DomainType.FINANCE:
                reply = FinanceProtocol.format_briefing(
                    headline=user_query,
                    key_metrics=[f"{d.title}: {d.content}" for d, _ in hits] or ["매칭된 내부 공시/지표 없음 (추가 근거 필요)"],
                    risks=["단일 지표 편향 주의 — 최신 DART/ECOS 원문 교차 확인 권장"],
                    sources=[d.source for d, _ in hits] or ["없음"],
                )
            else:
                top_code = hits[0][0].admiralty_code if hits and hits[0][0].admiralty_code else "F6"
                reply = OSINTProtocol.format_briefing(
                    topic=user_query,
                    admiralty_code=top_code,
                    hypotheses=[
                        {
                            "name": "H1: 주요 공개 지표 기반 추정",
                            "supporting": hits[0][0].content if hits else "공개 출처 근거 부족",
                            "contradicting": "단일 시점 관측 한계",
                            "assessment": "추가 교차 검증 필요",
                        }
                    ],
                    evidence=[f"[{d.source}] {d.title}" for d, _ in hits] or ["공개 출처 문서 미등록"],
                )
            st.markdown(reply)

        with st.expander("모델 입력용 Grounded Prompt (Multi-turn + RAG) 확인"):
            st.code(grounded_prompt, language="text")

    st.session_state.history.append(("assistant", reply))
