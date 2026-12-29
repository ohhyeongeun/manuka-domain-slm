"""Automated ingestion pipeline for OpenDART, BOK ECOS, and public Finance/OSINT RSS/Atom feeds.

Zero external dependencies beyond Python's standard library. Fetched records are
normalized into ``manuka_domain.rag.Document`` instances, deduplicated, optionally
persisted as JSONL, and indexed directly into ``HybridRAG``.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

from .config import DomainType
from .domains import evaluate_admiralty_code
from .rag import Document, HybridRAG

FetchFunc = Callable[[str, float], bytes]

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_USER_AGENT = "manuka-domain-slm/0.1 (+https://github.com/ohhyeongeun/manuka-domain-slm)"


def default_http_fetch(url: str, timeout: float = 15.0) -> bytes:
    """Fetch raw bytes from a URL with a polite User-Agent header."""
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _clean_text(raw: str, max_chars: int = 800) -> str:
    unescaped = html.unescape(raw or "")
    stripped = _HTML_TAG_RE.sub(" ", unescaped)
    normalized = _WHITESPACE_RE.sub(" ", stripped).strip()
    if len(normalized) > max_chars:
        return normalized[: max_chars - 3].rstrip() + "..."
    return normalized


def _stable_id(prefix: str, *parts: str) -> str:
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:12]
    return f"{prefix}-{digest}"


@dataclass(frozen=True)
class ECOSSeriesSpec:
    """Specification for a Bank of Korea ECOS statistical series."""

    stat_code: str
    item_code: str
    cycle: str  # "D", "M", "Q", "A"
    name: str
    unit: str = ""


DEFAULT_ECOS_SERIES: Sequence[ECOSSeriesSpec] = (
    ECOSSeriesSpec(stat_code="722Y001", item_code="0101000", cycle="M", name="한국은행 기준금리", unit="%"),
    ECOSSeriesSpec(stat_code="731Y001", item_code="0000001", cycle="M", name="원/달러 환율(종가)", unit="원"),
    ECOSSeriesSpec(stat_code="901Y009", item_code="0", cycle="M", name="소비자물가지수(총지수)", unit="2020=100"),
)


@dataclass(frozen=True)
class RSSFeedSpec:
    """Specification for a public RSS 2.0 or Atom feed."""

    name: str
    url: str
    domain: str = DomainType.OSINT.value
    admiralty_code: str = "B2"

    def __post_init__(self) -> None:
        if self.domain == DomainType.OSINT.value and self.admiralty_code:
            evaluate_admiralty_code(self.admiralty_code)


KOREAN_FINANCE_FEEDS: Sequence[RSSFeedSpec] = (
    RSSFeedSpec(
        name="금융위원회 보도자료",
        url="https://www.fsc.go.kr/about/fsc_bbs_rss/?fid=0111",
        domain=DomainType.FINANCE.value,
        admiralty_code="",
    ),
    RSSFeedSpec(
        name="금융위원회 보도설명",
        url="https://www.fsc.go.kr/about/fsc_bbs_rss/?fid=0112",
        domain=DomainType.FINANCE.value,
        admiralty_code="",
    ),
    RSSFeedSpec(
        name="한국은행 보도자료",
        url="https://www.bok.or.kr/portal/bbs/P0000559/news.rss?menuNo=200690",
        domain=DomainType.FINANCE.value,
        admiralty_code="",
    ),
    RSSFeedSpec(
        name="한국은행 금융시장 동향",
        url="https://www.bok.or.kr/portal/bbs/P0002017/news.rss?menuNo=200365",
        domain=DomainType.FINANCE.value,
        admiralty_code="",
    ),
    RSSFeedSpec(
        name="한국은행 경제전망보고서",
        url="https://www.bok.or.kr/portal/bbs/P0002359/news.rss?menuNo=200443",
        domain=DomainType.FINANCE.value,
        admiralty_code="",
    ),
)

KOREAN_OSINT_FEEDS: Sequence[RSSFeedSpec] = (
    RSSFeedSpec(
        name="통일부 보도자료",
        url="https://unikorea.go.kr/web/unikorea/rss/bbs_0000000000000004",
        domain=DomainType.OSINT.value,
        admiralty_code="A2",
    ),
    RSSFeedSpec(
        name="통일부 공지사항",
        url="https://unikorea.go.kr/web/unikorea/rss/bbs_0000000000000001",
        domain=DomainType.OSINT.value,
        admiralty_code="A2",
    ),
    RSSFeedSpec(
        name="외교부 보도자료",
        url="https://www.mofa.go.kr/www/brd/rss.do?brdId=235",
        domain=DomainType.OSINT.value,
        admiralty_code="A2",
    ),
)

KOREAN_PUBLIC_FEEDS: Sequence[RSSFeedSpec] = (
    *KOREAN_FINANCE_FEEDS,
    *KOREAN_OSINT_FEEDS,
)

DEFAULT_OSINT_FEEDS: Sequence[RSSFeedSpec] = (
    RSSFeedSpec(
        name="UN News - Peace and Security",
        url="https://news.un.org/feed/subscribe/en/news/topic/peace-and-security/feed/rss.xml",
        domain=DomainType.OSINT.value,
        admiralty_code="A2",
    ),
    RSSFeedSpec(
        name="ReliefWeb Updates",
        url="https://reliefweb.int/updates/rss.xml",
        domain=DomainType.OSINT.value,
        admiralty_code="B2",
    ),
    RSSFeedSpec(
        name="CSIS Analysis",
        url="https://www.csis.org/analysis/feed",
        domain=DomainType.OSINT.value,
        admiralty_code="B2",
    ),
)

ALL_DEFAULT_FEEDS: Sequence[RSSFeedSpec] = (
    *KOREAN_PUBLIC_FEEDS,
    *DEFAULT_OSINT_FEEDS,
)

FEED_PRESETS: Dict[str, Sequence[RSSFeedSpec]] = {
    "all": ALL_DEFAULT_FEEDS,
    "kr_public": KOREAN_PUBLIC_FEEDS,
    "kr_finance": KOREAN_FINANCE_FEEDS,
    "kr_osint": KOREAN_OSINT_FEEDS,
    "global_osint": DEFAULT_OSINT_FEEDS,
    "finance": KOREAN_FINANCE_FEEDS,
    "osint": (*KOREAN_OSINT_FEEDS, *DEFAULT_OSINT_FEEDS),
}


def get_feed_presets(preset: str = "all") -> List[RSSFeedSpec]:
    """Return a list of RSSFeedSpec entries for a named preset."""
    key = preset.strip().lower()
    if key not in FEED_PRESETS:
        valid = ", ".join(sorted(FEED_PRESETS.keys()))
        raise ValueError(f"Unknown RSS preset {preset!r}. Expected one of: {valid}")
    return list(FEED_PRESETS[key])


class DARTFetcher:
    """Fetches corporate disclosure filings from FSS OpenDART (list.json)."""

    ENDPOINT = "https://opendart.fss.or.kr/api/list.json"

    def __init__(
        self,
        api_key: Optional[str] = None,
        http_fetch: FetchFunc = default_http_fetch,
        timeout: float = 15.0,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("DART_API_KEY", "")
        self.http_fetch = http_fetch
        self.timeout = timeout

    def fetch(
        self,
        days: int = 7,
        corp_code: Optional[str] = None,
        page_count: int = 20,
    ) -> List[Document]:
        if not self.api_key:
            raise RuntimeError("DART_API_KEY is not configured.")

        now = datetime.now(timezone.utc)
        bgn_de = (now - timedelta(days=max(days, 1))).strftime("%Y%m%d")
        end_de = now.strftime("%Y%m%d")

        params = {
            "crtfc_key": self.api_key,
            "bgn_de": bgn_de,
            "end_de": end_de,
            "page_no": "1",
            "page_count": str(min(max(page_count, 1), 100)),
        }
        if corp_code:
            params["corp_code"] = corp_code

        url = f"{self.ENDPOINT}?{urllib.parse.urlencode(params)}"
        payload = json.loads(self.http_fetch(url, self.timeout).decode("utf-8"))

        status = payload.get("status", "")
        if status == "013":  # No disclosures found
            return []
        if status != "000":
            raise RuntimeError(f"OpenDART error {status}: {payload.get('message', 'unknown')}")

        docs: List[Document] = []
        for item in payload.get("list", []):
            rcept_no = str(item.get("rcept_no", "")).strip()
            corp_name = str(item.get("corp_name", "")).strip()
            report_nm = str(item.get("report_nm", "")).strip()
            rcept_dt = str(item.get("rcept_dt", "")).strip()
            flr_nm = str(item.get("flr_nm", "")).strip()
            rm = str(item.get("rm", "")).strip()
            if not (corp_name and report_nm):
                continue

            viewer_url = f"https://dart.fss.or.kr/dsaf001/main.do?rcpNo={rcept_no}" if rcept_no else ""
            remark_note = f" / 비고: {rm}" if rm else ""
            content = (
                f"{corp_name} 공시 '{report_nm}' (접수일: {rcept_dt}, 제출인: {flr_nm}{remark_note})."
            )
            docs.append(
                Document(
                    doc_id=f"dart-{rcept_no}" if rcept_no else _stable_id("dart", corp_name, report_nm, rcept_dt),
                    title=f"[DART] {corp_name} - {report_nm}",
                    content=content,
                    source="OpenDART",
                    domain=DomainType.FINANCE.value,
                    metadata={
                        "corp_name": corp_name,
                        "rcept_no": rcept_no,
                        "rcept_dt": rcept_dt,
                        "url": viewer_url,
                    },
                )
            )
        return docs


class ECOSFetcher:
    """Fetches macroeconomic indicators from Bank of Korea ECOS Open API."""

    BASE_URL = "https://ecos.bok.or.kr/api/StatisticSearch"

    def __init__(
        self,
        api_key: Optional[str] = None,
        series: Sequence[ECOSSeriesSpec] = DEFAULT_ECOS_SERIES,
        http_fetch: FetchFunc = default_http_fetch,
        timeout: float = 15.0,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("ECOS_API_KEY", "")
        self.series = list(series)
        self.http_fetch = http_fetch
        self.timeout = timeout

    def fetch(self, months: int = 6) -> List[Document]:
        if not self.api_key:
            raise RuntimeError("ECOS_API_KEY is not configured.")

        now = datetime.now(timezone.utc)
        start_dt = now - timedelta(days=max(months, 1) * 31)
        docs: List[Document] = []

        for spec in self.series:
            if spec.cycle == "M":
                start_p = start_dt.strftime("%Y%m")
                end_p = now.strftime("%Y%m")
            elif spec.cycle == "D":
                start_p = start_dt.strftime("%Y%m%d")
                end_p = now.strftime("%Y%m%d")
            else:
                start_p = start_dt.strftime("%Y")
                end_p = now.strftime("%Y")

            url = (
                f"{self.BASE_URL}/{urllib.parse.quote(self.api_key)}/json/kr/1/50/"
                f"{spec.stat_code}/{spec.cycle}/{start_p}/{end_p}/{spec.item_code}"
            )
            payload = json.loads(self.http_fetch(url, self.timeout).decode("utf-8"))
            if "RESULT" in payload and "StatisticSearch" not in payload:
                code = payload["RESULT"].get("CODE", "")
                if code == "INFO-200":  # No data
                    continue
                raise RuntimeError(f"ECOS error {code}: {payload['RESULT'].get('MESSAGE', '')}")

            rows = payload.get("StatisticSearch", {}).get("row", [])
            if not rows:
                continue

            rows_sorted = sorted(rows, key=lambda r: str(r.get("TIME", "")))
            latest = rows_sorted[-1]
            prev = rows_sorted[-2] if len(rows_sorted) >= 2 else None

            latest_val = str(latest.get("DATA_VALUE", "")).strip()
            latest_time = str(latest.get("TIME", "")).strip()
            unit_name = str(latest.get("UNIT_NAME", "")).strip() or spec.unit

            delta_note = ""
            if prev is not None:
                prev_val = str(prev.get("DATA_VALUE", "")).strip()
                prev_time = str(prev.get("TIME", "")).strip()
                delta_note = f" (직전 {prev_time}: {prev_val}{unit_name})"

            recent_trail = ", ".join(
                f"{r.get('TIME')}:{r.get('DATA_VALUE')}" for r in rows_sorted[-4:]
            )
            content = (
                f"{spec.name} 최신치({latest_time})는 {latest_val}{unit_name}{delta_note}입니다. "
                f"최근 추이: [{recent_trail}]."
            )
            docs.append(
                Document(
                    doc_id=_stable_id("ecos", spec.stat_code, spec.item_code, latest_time),
                    title=f"[BOK ECOS] {spec.name} ({latest_time})",
                    content=content,
                    source="BOK ECOS",
                    domain=DomainType.FINANCE.value,
                    metadata={
                        "stat_code": spec.stat_code,
                        "item_code": spec.item_code,
                        "time": latest_time,
                        "value": latest_val,
                        "unit": unit_name,
                    },
                )
            )
        return docs


class OSINTRSSFetcher:
    """Fetches and parses public RSS 2.0 and Atom XML feeds for Finance & OSINT RAG."""

    def __init__(
        self,
        feeds: Sequence[RSSFeedSpec] = ALL_DEFAULT_FEEDS,
        http_fetch: FetchFunc = default_http_fetch,
        timeout: float = 15.0,
    ) -> None:
        self.feeds = list(feeds)
        self.http_fetch = http_fetch
        self.timeout = timeout

    @staticmethod
    def parse_feed_xml(xml_bytes: bytes, spec: RSSFeedSpec, limit: int = 10) -> List[Document]:
        root = ET.fromstring(xml_bytes)
        docs: List[Document] = []

        # RSS 2.0: <rss><channel><item>...
        rss_items = root.findall(".//item")
        if rss_items:
            for item in rss_items[:limit]:
                title = _clean_text(item.findtext("title") or "", max_chars=240)
                desc = _clean_text(item.findtext("description") or "", max_chars=800)
                link = (item.findtext("link") or "").strip()
                pub_date = (item.findtext("pubDate") or "").strip()
                if not title:
                    continue
                docs.append(
                    Document(
                        doc_id=_stable_id("rss", spec.name, link or title),
                        title=title,
                        content=desc or title,
                        source=spec.name,
                        domain=spec.domain,
                        admiralty_code=spec.admiralty_code if spec.domain == DomainType.OSINT.value else "",
                        metadata={"url": link, "published": pub_date, "feed_url": spec.url},
                    )
                )
            return docs

        # Atom 1.0: <feed xmlns="http://www.w3.org/2005/Atom"><entry>...
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        atom_entries = root.findall("atom:entry", ns) or root.findall(".//entry")
        for entry in atom_entries[:limit]:
            title_el = entry.find("atom:title", ns)
            if title_el is None:
                title_el = entry.find("title")
            summary_el = entry.find("atom:summary", ns)
            if summary_el is None:
                summary_el = entry.find("atom:content", ns) or entry.find("summary") or entry.find("content")
            updated_el = entry.find("atom:updated", ns)
            if updated_el is None:
                updated_el = entry.find("updated")
            link_el = entry.find("atom:link", ns)
            if link_el is None:
                link_el = entry.find("link")

            title = _clean_text(title_el.text if title_el is not None and title_el.text else "", max_chars=240)
            summary = _clean_text(summary_el.text if summary_el is not None and summary_el.text else "", max_chars=800)
            link = link_el.attrib.get("href", "").strip() if link_el is not None else ""
            published = (updated_el.text or "").strip() if updated_el is not None else ""
            if not title:
                continue
            docs.append(
                Document(
                    doc_id=_stable_id("atom", spec.name, link or title),
                    title=title,
                    content=summary or title,
                    source=spec.name,
                    domain=spec.domain,
                    admiralty_code=spec.admiralty_code if spec.domain == DomainType.OSINT.value else "",
                    metadata={"url": link, "published": published, "feed_url": spec.url},
                )
            )
        return docs

    def fetch(self, limit_per_feed: int = 10) -> tuple[List[Document], Dict[str, str]]:
        docs: List[Document] = []
        errors: Dict[str, str] = {}
        for spec in self.feeds:
            try:
                raw = self.http_fetch(spec.url, self.timeout)
                docs.extend(self.parse_feed_xml(raw, spec, limit=limit_per_feed))
            except Exception as exc:  # noqa: BLE001
                errors[spec.name] = str(exc)
        return docs, errors


PublicRSSFetcher = OSINTRSSFetcher


@dataclass
class IngestionReport:
    """Summary of a pipeline execution across all configured sources."""

    added_count: int
    total_fetched: int
    counts_by_source: Dict[str, int] = field(default_factory=dict)
    errors: Dict[str, str] = field(default_factory=dict)


class IngestionPipeline:
    """Coordinates DART, ECOS, and public RSS fetchers with deduplication and RAG indexing."""

    def __init__(
        self,
        dart: Optional[DARTFetcher] = None,
        ecos: Optional[ECOSFetcher] = None,
        osint_rss: Optional[OSINTRSSFetcher] = None,
    ) -> None:
        self.dart = dart
        self.ecos = ecos
        self.osint_rss = osint_rss

    def collect(
        self,
        dart_days: int = 7,
        dart_limit: int = 20,
        ecos_months: int = 6,
        rss_limit: int = 10,
    ) -> tuple[List[Document], IngestionReport]:
        collected: List[Document] = []
        counts: Dict[str, int] = {}
        errors: Dict[str, str] = {}

        if self.dart is not None:
            try:
                dart_docs = self.dart.fetch(days=dart_days, page_count=dart_limit)
                collected.extend(dart_docs)
                counts["OpenDART"] = len(dart_docs)
            except Exception as exc:  # noqa: BLE001
                errors["OpenDART"] = str(exc)

        if self.ecos is not None:
            try:
                ecos_docs = self.ecos.fetch(months=ecos_months)
                collected.extend(ecos_docs)
                counts["BOK ECOS"] = len(ecos_docs)
            except Exception as exc:  # noqa: BLE001
                errors["BOK ECOS"] = str(exc)

        if self.osint_rss is not None:
            rss_docs, rss_errors = self.osint_rss.fetch(limit_per_feed=rss_limit)
            collected.extend(rss_docs)
            counts["Public RSS"] = len(rss_docs)
            errors.update(rss_errors)

        unique_docs: List[Document] = []
        seen_ids = set()
        for doc in collected:
            if doc.doc_id not in seen_ids:
                seen_ids.add(doc.doc_id)
                unique_docs.append(doc)

        report = IngestionReport(
            added_count=len(unique_docs),
            total_fetched=len(collected),
            counts_by_source=counts,
            errors=errors,
        )
        return unique_docs, report

    def ingest_into_rag(
        self,
        rag: HybridRAG,
        dart_days: int = 7,
        dart_limit: int = 20,
        ecos_months: int = 6,
        rss_limit: int = 10,
        save_path: Optional[Path] = None,
    ) -> IngestionReport:
        docs, report = self.collect(
            dart_days=dart_days,
            dart_limit=dart_limit,
            ecos_months=ecos_months,
            rss_limit=rss_limit,
        )
        before = len(rag.documents)
        rag.add_documents(docs)
        report.added_count = len(rag.documents) - before
        if save_path is not None:
            rag.save_jsonl(save_path)
        return report


def save_documents_jsonl(docs: Iterable[Document], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for doc in docs:
            f.write(
                json.dumps(
                    {
                        "doc_id": doc.doc_id,
                        "title": doc.title,
                        "content": doc.content,
                        "source": doc.source,
                        "domain": doc.domain,
                        "admiralty_code": doc.admiralty_code,
                        "metadata": doc.metadata,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def load_documents_jsonl(path: Path) -> List[Document]:
    docs: List[Document] = []
    if not path.exists():
        return docs
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            docs.append(
                Document(
                    doc_id=row["doc_id"],
                    title=row["title"],
                    content=row["content"],
                    source=row["source"],
                    domain=row.get("domain", DomainType.FINANCE.value),
                    admiralty_code=row.get("admiralty_code", ""),
                    metadata=row.get("metadata", {}),
                )
            )
    return docs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect OpenDART, BOK ECOS, and public Finance/OSINT RSS feeds into a HybridRAG JSONL corpus."
    )
    parser.add_argument("--out", type=Path, default=Path("data/rag_corpus.jsonl"))
    parser.add_argument("--dart-days", type=int, default=7)
    parser.add_argument("--dart-limit", type=int, default=20)
    parser.add_argument("--ecos-months", type=int, default=6)
    parser.add_argument("--rss-limit", type=int, default=10)
    parser.add_argument(
        "--rss-preset",
        choices=sorted(FEED_PRESETS.keys()),
        default="all",
        help="RSS preset group (default: all = KR public Finance/OSINT + Global OSINT)",
    )
    parser.add_argument("--skip-dart", action="store_true")
    parser.add_argument("--skip-ecos", action="store_true")
    parser.add_argument("--skip-rss", action="store_true")
    args = parser.parse_args()

    pipeline = IngestionPipeline(
        dart=None if args.skip_dart else DARTFetcher(),
        ecos=None if args.skip_ecos else ECOSFetcher(),
        osint_rss=None if args.skip_rss else OSINTRSSFetcher(feeds=get_feed_presets(args.rss_preset)),
    )
    rag = HybridRAG()
    if args.out.exists():
        rag.load_jsonl(args.out)

    report = pipeline.ingest_into_rag(
        rag,
        dart_days=args.dart_days,
        dart_limit=args.dart_limit,
        ecos_months=args.ecos_months,
        rss_limit=args.rss_limit,
        save_path=args.out,
    )
    print(f"Total indexed documents: {len(rag.documents)} (newly added: {report.added_count})")
    print(f"Counts by source: {report.counts_by_source}")
    if report.errors:
        print(f"Partial source errors: {report.errors}")


if __name__ == "__main__":
    main()
