"""Domain protocols for Finance (DART/ECOS/Risk) and Legal OSINT (NATO Admiralty & ACH)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

SOURCE_RELIABILITY: Dict[str, str] = {
    "A": "완전 신뢰 (Completely reliable)",
    "B": "대체로 신뢰 (Usually reliable)",
    "C": "보통 신뢰 (Fairly reliable)",
    "D": "대체로 비신뢰 (Not usually reliable)",
    "E": "신뢰 불가 (Unreliable)",
    "F": "신뢰도 판단 불가 (Reliability cannot be judged)",
}

INFO_CREDIBILITY: Dict[str, str] = {
    "1": "타 출처로 확인됨 (Confirmed by other sources)",
    "2": "사실일 가능성 높음 (Probably true)",
    "3": "사실일 가능성 있음 (Possibly true)",
    "4": "의심스러움 (Doubtful)",
    "5": "사실이 아닐 가능성 높음 (Improbable)",
    "6": "진위 판단 불가 (Truth cannot be judged)",
}


@dataclass(frozen=True)
class AdmiraltyRating:
    code: str
    reliability_label: str
    credibility_label: str


def evaluate_admiralty_code(code: str) -> AdmiraltyRating:
    """Validate and decode a 2-character NATO Admiralty Code (e.g., 'B2')."""
    normalized = code.strip().upper()
    if len(normalized) != 2 or normalized[0] not in SOURCE_RELIABILITY or normalized[1] not in INFO_CREDIBILITY:
        raise ValueError(f"Invalid NATO Admiralty Code: {code!r}. Expected A-F + 1-6 (e.g., 'B2').")
    return AdmiraltyRating(
        code=normalized,
        reliability_label=SOURCE_RELIABILITY[normalized[0]],
        credibility_label=INFO_CREDIBILITY[normalized[1]],
    )


class FinanceProtocol:
    """Structured output contract and compliance disclaimer for financial analysis."""

    DISCLAIMER = (
        "※ 본 출력은 공개 공시·거시지표 기반의 정보 정리이며, 특정 종목의 매수·매도를 권유하는 "
        "투자 자문이 아닙니다."
    )

    @classmethod
    def format_briefing(
        cls,
        headline: str,
        key_metrics: List[str],
        risks: List[str],
        sources: List[str],
    ) -> str:
        sections = [
            f"### [금융 브리핑] {headline}",
            "**핵심 지표 및 공시 요약**",
            *[f"- {m}" for m in key_metrics],
            "**주요 리스크 요인**",
            *[f"- {r}" for r in risks],
            "**참조 출처**",
            *[f"- {s}" for s in sources],
            "",
            cls.DISCLAIMER,
        ]
        return "\n".join(sections)


class OSINTProtocol:
    """Structured Open-Source Intelligence (OSINT) briefing with NATO grading & ACH matrix."""

    DISCLAIMER = (
        "※ 본 분석은 합법적으로 공개된 출처(OSINT)만을 교차 검증한 연구용 브리핑이며, "
        "비공개·기밀 정보를 포함하지 않습니다."
    )

    @classmethod
    def format_briefing(
        cls,
        topic: str,
        admiralty_code: str,
        hypotheses: List[Dict[str, str]],
        evidence: List[str],
    ) -> str:
        rating = evaluate_admiralty_code(admiralty_code)
        lines = [
            f"### [OSINT 브리핑] {topic}",
            f"- **출처 평가 (NATO {rating.code})**: {rating.reliability_label} / {rating.credibility_label}",
            "",
            "**경쟁 가설 분석 (ACH Matrix)**",
            "| 가설 | 지지 근거 | 반증/불확실성 | 평가 |",
            "|---|---|---|---|",
        ]
        for h in hypotheses:
            lines.append(
                f"| {h.get('name', '-')} | {h.get('supporting', '-')} | "
                f"{h.get('contradicting', '-')} | {h.get('assessment', '-')} |"
            )
        lines.append("")
        lines.append("**공개 출처 교차 검증 목록**")
        lines.extend(f"- {e}" for e in evidence)
        lines.append("")
        lines.append(cls.DISCLAIMER)
        return "\n".join(lines)
