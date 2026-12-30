# Manuka Domain SLM (Finance & OSINT)

[`Chika1472/manuka-chat`](https://github.com/Chika1472/manuka-chat)의 순수 PyTorch 소형 한국어 언어모델(`GPTScratch`) 설계를 분석·고도화하여, **금융(Finance / Quant)** 및 **국가정보 공개출처분석(OSINT)** 도메인에 특화한 오픈소스 SLM + LoRA + Hybrid RAG 워크벤치입니다.

---

## 1. 원본 `manuka-chat` 분석 및 파인튜닝 타당성 판단

원본 [`Chika1472/manuka-chat`](https://github.com/Chika1472/manuka-chat)은 외부 모델 라이브러리 없이 PyTorch로 직접 구현한 **42.3M(`0527`) / 81.4M(`0611`) 한국어 디코더 전용 Transformer**(RoPE · RMSNorm · QK-Norm · SwiGLU · 임베딩 가중치 공유 · SentencePiece Unigram)와 Streamlit 메신저 데모(`newmanuka/` v3~v5 포함)로 구성되어 있습니다.

### 기술적 판단: 81.4M 소형 모델을 금융·국가정보로 바로 파인튜닝할 수 있는가?

| 관점 | 판단 | 근거 및 대응 전략 |
| :--- | :--- | :--- |
| **81.4M 가중치 단독 파인튜닝** | **한계 명확 (비권장)** | 81.4M 파라미터와 512 문맥 길이, 단일 턴 구조만으로는 최신 거시경제·공시 수치나 다단계 지정학 추론을 가중치에 담기 어렵고 환각(Hallucination) 위험이 큼 |
| **출력 형식·도메인 문체 특화 (LoRA + RAG)** | **적합 (권장)** | 모델이 지식을 암기하는 대신 **Hybrid RAG로 최신 공시(DART/ECOS/SEC)·공개출처(OSINT)를 주입**하고, 순수 PyTorch **LoRA 어댑터**로 구조화된 브리핑 형식(리스크 분리, NATO A1~F6, ACH 매트릭스)을 학습 |
| **실무급 복합 추론 확장** | **QLoRA 브리지 병행** | 동일한 JSONL 데이터 스키마로 3B~8B급 한국어 모델(`Qwen2.5-3B-Instruct`, `EXAONE-3.5` 등)을 학습할 수 있는 `train_qlora_hf.py` 파이프라인 동시 제공 |

---

## 2. 핵심 고도화 사항 (`manuka-chat` 대비)

| 영역 | 기존 `manuka-chat` (0527/0611) | 고도화 `manuka-domain-slm` |
| :--- | :--- | :--- |
| **어텐션 / 문맥** | MHA (`n_kv_heads == n_heads`), 512 토큰, 단일 턴 | **GQA (`n_kv_heads < n_heads`)**, 최대 **2048 토큰(NTK RoPE 스케일링)**, **Multi-turn** |
| **토크나이저** | 일반 대화용 SentencePiece | **도메인 특수 토큰(`DOMAIN_SPECIAL_TOKENS`) 원자 등록** SentencePiece Unigram 학습기(`train_tokenizer.py`) |
| **도메인 적응** | 전체 가중치 SFT | 외부 의존성 없는 **순수 PyTorch `LoRALinear` 주입·병합(`merge_lora`)** + 3B~8B용 **QLoRA 브리지** |
| **데이터 파이프라인** | 정적 말뭉치 수동 전처리 | **OpenDART · BOK ECOS · 국내 공공기관(금융위·한은·통일부·외교부) & 해외 OSINT RSS 수집기** → **LoRA SFT JSONL 자동 빌더(`dataset_builder.py`)** |
| **추론 엔진** | 단일 턴 정적 생성 | **KV-Cache 스트리밍 생성기(`ManukaDomainGenerator`)** + Base/LoRA/SentencePiece 자동 로드·캐싱 |
| **도메인 프로토콜** | 일상 구어체 응답 | **Finance**: 공시/지표·리스크 분리 + 비투자자문 면책<br>**OSINT**: **NATO Admiralty Code(A1~F6)** 검증 + **ACH(경쟁가설분석)** 매트릭스 |
| **UI / 테스트** | 단일 턴 메신저 | 멀티턴 **Domain Workbench**, 실시간 스트리밍 추론 & 프리셋별 피드 수집, `pytest` 단위 테스트 완비 |

---

## 3. 저장소 구조

```text
manuka-domain-slm/
├── manuka_domain/
│   ├── config.py          # ModelConfig (Manuka 0611 호환 프리셋 포함), LoRAConfig, DomainType
│   ├── model.py           # ManukaDomainGPT (GQA, RoPE, QK-Norm, SwiGLU, KV-Cache, LoRALinear)
│   ├── inference.py       # KV-Cache 스트리밍 추론기 (ManukaDomainGenerator, SentencePiece/Byte 토크나이저)
│   ├── rag.py             # 무의존성 Hybrid BM25 + TF-IDF RAG (중복 제거·JSONL 영속화)
│   ├── ingest.py          # OpenDART · BOK ECOS · 국내 공공기관(금융위/한은/통일부/외교부) & 해외 OSINT RSS 자동 수집기
│   ├── dataset_builder.py # RAG 코퍼스(data/rag_corpus.jsonl) → Finance/OSINT LoRA SFT JSONL 자동 빌더
│   ├── train_tokenizer.py # 도메인 특수 토큰 포함 SentencePiece Unigram 토크나이저 학습기
│   ├── domains.py         # FinanceProtocol & OSINTProtocol (NATO A1~F6 검증, ACH 매트릭스)
│   ├── train_lora.py      # 순수 PyTorch LoRA SFT 학습기 (응답 토큰 전용 -100 손실 마스킹)
│   └── train_qlora_hf.py  # 실무 확장용 3B~8B QLoRA 파인튜닝 레시피 (PEFT + TRL)
├── data/
│   ├── finance_sft_sample.jsonl  # DART/ECOS/SEC 기반 금융 SFT 샘플
│   └── osint_sft_sample.jsonl    # AIS/VIIRS/무역통계 기반 OSINT ACH SFT 샘플
├── app/
│   └── workbench.py       # Streamlit 멀티턴 금융·OSINT 워크벤치 (KV-Cache 실시간 스트리밍 + 피드 수집)
├── tests/
│   ├── test_core.py            # GQA KV-cache 정합성, LoRA 병합 등가성, RAG, 프로토콜 단위 테스트
│   ├── test_ingest.py          # OpenDART · BOK ECOS · 국내 공공기관 & 글로벌 RSS/Atom 파싱·도메인 격리 테스트
│   ├── test_dataset_builder.py # RAG 코퍼스 → SFT JSONL 변환, 교차검증 쌍 생성, train_lora 연동 E2E 테스트
│   ├── test_tokenizer.py       # SentencePiece 도메인 특수 토큰 원자 인코딩 및 LoRA·추론 연동 테스트
│   └── test_inference.py       # LoRA 학습→로드→KV-Cache 스트리밍·병합 등가성·긴 프롬프트 트렁케이션 테스트
├── pyproject.toml
├── requirements.txt
└── LICENSE (MIT)
```

---

## 4. 시작하기

### 설치 및 테스트

```bash
git clone https://github.com/ohhyeongeun/manuka-domain-slm.git
cd manuka-domain-slm
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --no-deps

# 핵심 · 수집 · 데이터셋 빌더 · 토크나이저 · KV-Cache 추론 전체 단위 테스트 실행
pytest -v
```

### 1단계: DART · ECOS · 국내 공공기관 & 해외 OSINT RSS 자동 수집

```bash
# 선택: OpenDART / 한국은행 ECOS API 키 설정
export DART_API_KEY="YOUR_OPENDART_KEY"
export ECOS_API_KEY="YOUR_ECOS_KEY"

# 전체 수집 (OpenDART + BOK ECOS + 국내 공공기관 RSS + 해외 OSINT RSS)
python -m manuka_domain.ingest \
  --out data/rag_corpus.jsonl \
  --rss-preset all \
  --dart-days 7 \
  --ecos-months 6 \
  --rss-limit 10

# API 키 없이 국내 공공기관(금융위·한은·통일부·외교부) RSS만 수집
python -m manuka_domain.ingest --skip-dart --skip-ecos --rss-preset kr_public --out data/rag_corpus.jsonl
```

### 2단계: 수집된 RAG 코퍼스로 LoRA SFT 데이터셋 및 도메인 토크나이저 학습

```bash
# 2-1) 금융 / OSINT 전체 SFT 데이터셋 생성 (단일 문서 + 교차 검증 쌍, train/val 분할 포함)
python -m manuka_domain.dataset_builder \
  --corpus data/rag_corpus.jsonl \
  --out-dir data/sft \
  --domain all \
  --val-ratio 0.1

# 2-2) 도메인 특수 토큰(<|domain:finance|>, <|domain:osint|>, <|context|>, <|user|>, <|assistant|>) 포함 SentencePiece 학습
python -m manuka_domain.train_tokenizer \
  --inputs data/rag_corpus.jsonl data/sft/sft_all.jsonl \
  --output-dir checkpoints/tokenizer \
  --vocab-size 32000
```

### 3단계: 순수 PyTorch LoRA 파인튜닝 & 워크벤치 실시간 추론

```bash
# 1) 생성된 SFT 데이터셋과 도메인 토크나이저로 금융 / OSINT LoRA 어댑터 학습
python -m manuka_domain.train_lora \
  --data data/sft/sft_finance_train.jsonl \
  --domain finance \
  --spm checkpoints/tokenizer/manuka_domain_spm.model \
  --epochs 3

python -m manuka_domain.train_lora \
  --data data/sft/sft_osint_train.jsonl \
  --domain osint \
  --spm checkpoints/tokenizer/manuka_domain_spm.model \
  --epochs 3

# 2) Streamlit 워크벤치 실행 (사이드바에서 Base/LoRA/SPM 경로 지정 후 KV-Cache 스트리밍 추론)
streamlit run app/workbench.py
```

### Python 코드에서 KV-Cache 추론 직접 사용

```python
from manuka_domain import GenerationConfig, ManukaDomainGenerator

gen = ManukaDomainGenerator.from_paths(
    base_ckpt="model/manuka-model-0611/model.pt",
    adapter_path="checkpoints/adapters/lora_finance.pt",
    spm_path="checkpoints/tokenizer/manuka_domain_spm.model",
    merge_adapter=True,
)
result = gen.generate("한국은행 기준금리 동결 시사점을 브리핑해 줘.", GenerationConfig(seed=42))
print(result.text, result.token_count, f"{result.elapsed_seconds:.2f}s")
```

### 실무급 3B~8B 모델 QLoRA 파인튜닝 (선택)

```bash
pip install -e ".[qlora]"
python -m manuka_domain.train_qlora_hf \
  --base-model Qwen/Qwen2.5-3B-Instruct \
  --data data/sft/sft_finance_train.jsonl \
  --output checkpoints/qlora_finance
```

---

## 5. 면책 및 윤리 고지 (Disclaimer)

- **금융 도메인**: 본 저장소의 코드와 모델 출력은 공개 공시(DART·SEC) 및 거시경제 지표(BOK ECOS, 금융위원회·한국은행 공개 보도자료 등)를 정리하는 연구·분석 도구이며, 특정 금융상품의 매수·매도를 권유하는 투자 자문이 아닙니다.
- **국가정보(OSINT) 도메인**: 본 도구는 합법적으로 공개된 출처(Open-Source Intelligence: 통일부·외교부 공개 보도자료, 위성 야간조도, 공개 AIS 항적, 국제기구·싱크탱크 공개 RSS 등)의 교차 검증 및 가설 분석(ACH)만을 목적으로 합니다. 비공개·기밀 정보 처리나 불법 정보 수집을 지원하지 않습니다.

## 6. 출처 (Attribution)

- 아키텍처 기반 및 영감: [`Chika1472/manuka-chat`](https://github.com/Chika1472/manuka-chat)
- 라이선스: MIT License
