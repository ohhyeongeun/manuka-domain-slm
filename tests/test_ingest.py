"""Offline unit tests for OpenDART, BOK ECOS, Korean public & global OSINT RSS/Atom ingestion."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from manuka_domain.config import DomainType
from manuka_domain.domains import evaluate_admiralty_code
from manuka_domain.ingest import (
    ALL_DEFAULT_FEEDS,
    DEFAULT_OSINT_FEEDS,
    KOREAN_FINANCE_FEEDS,
    KOREAN_OSINT_FEEDS,
    KOREAN_PUBLIC_FEEDS,
    DARTFetcher,
    ECOSFetcher,
    ECOSSeriesSpec,
    IngestionPipeline,
    OSINTRSSFetcher,
    RSSFeedSpec,
    get_feed_presets,
)
from manuka_domain.rag import HybridRAG

SAMPLE_DART_JSON = {
    "status": "000",
    "message": "정상",
    "list": [
        {
            "corp_name": "삼성전자",
            "report_nm": "분기보고서 (2026.09)",
            "rcept_no": "20261114000123",
            "flr_nm": "삼성전자",
            "rcept_dt": "20261114",
            "rm": "유",
        }
    ],
}

SAMPLE_ECOS_JSON = {
    "StatisticSearch": {
        "list_total_count": 2,
        "row": [
            {"TIME": "202610", "DATA_VALUE": "3.00", "UNIT_NAME": "연%"},
            {"TIME": "202611", "DATA_VALUE": "2.75", "UNIT_NAME": "연%"},
        ],
    }
}

SAMPLE_RSS_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Test OSINT Feed</title>
    <item>
      <title>Northeast Asia Maritime Traffic Alert</title>
      <link>https://example.org/osint/1</link>
      <description><![CDATA[<p>Port congestion increased by <b>30%</b> in open AIS logs.</p>]]></description>
      <pubDate>Tue, 29 Dec 2026 09:00:00 GMT</pubDate>
    </item>
  </channel>
</rss>
"""

SAMPLE_ATOM_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Test Atom Feed</title>
  <entry>
    <title>Border Industrial Zone Nighttime Light Rebound</title>
    <link href="https://example.org/atom/1" />
    <summary>VIIRS radiance rose for two consecutive quarters.</summary>
    <updated>2026-12-28T12:00:00Z</updated>
  </entry>
</feed>
"""

SAMPLE_FSC_RSS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>금융위원회 보도자료</title>
    <item>
      <title>가계부채 관리 강화 및 스트레스 DSR 3단계 시행 안내</title>
      <link>https://www.fsc.go.kr/no010101/99901</link>
      <description><![CDATA[<p>금융위원회는 <b>스트레스 DSR</b> 적용 범위를 확대한다.</p>]]></description>
      <pubDate>Tue, 29 Dec 2026 09:00:00 +0900</pubDate>
    </item>
  </channel>
</rss>
""".encode("utf-8")

SAMPLE_MOU_RSS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>통일부 보도자료</title>
    <item>
      <title>2026년 4분기 북한 경제·사회 동향 공개 브리핑</title>
      <link>https://unikorea.go.kr/web/unikorea/bbs/99902</link>
      <description><![CDATA[접경지역 물가 및 비공식 시장 동향을 공개 자료 기준으로 정리했다.]]></description>
      <pubDate>Tue, 29 Dec 2026 10:00:00 +0900</pubDate>
    </item>
  </channel>
</rss>
""".encode("utf-8")


def test_dart_fetcher_parses_disclosures() -> None:
    def fake_fetch(url: str, timeout: float) -> bytes:
        assert "opendart.fss.or.kr/api/list.json" in url
        return json.dumps(SAMPLE_DART_JSON).encode("utf-8")

    fetcher = DARTFetcher(api_key="test-key", http_fetch=fake_fetch)
    docs = fetcher.fetch(days=7)

    assert len(docs) == 1
    assert docs[0].doc_id == "dart-20261114000123"
    assert docs[0].domain == DomainType.FINANCE.value
    assert "삼성전자" in docs[0].title
    assert "20261114" in docs[0].content


def test_ecos_fetcher_parses_macro_series() -> None:
    def fake_fetch(url: str, timeout: float) -> bytes:
        assert "ecos.bok.or.kr/api/StatisticSearch" in url
        return json.dumps(SAMPLE_ECOS_JSON).encode("utf-8")

    spec = ECOSSeriesSpec(stat_code="722Y001", item_code="0101000", cycle="M", name="기준금리", unit="%")
    fetcher = ECOSFetcher(api_key="test-key", series=[spec], http_fetch=fake_fetch)
    docs = fetcher.fetch(months=3)

    assert len(docs) == 1
    assert docs[0].source == "BOK ECOS"
    assert "2.75연%" in docs[0].content
    assert "직전 202610: 3.00연%" in docs[0].content


def test_osint_rss_and_atom_parsing_and_admiralty() -> None:
    rss_spec = RSSFeedSpec(name="Maritime RSS", url="https://example.org/rss", admiralty_code="B2")
    atom_spec = RSSFeedSpec(name="VIIRS Atom", url="https://example.org/atom", admiralty_code="A2")

    rss_docs = OSINTRSSFetcher.parse_feed_xml(SAMPLE_RSS_XML, rss_spec)
    assert len(rss_docs) == 1
    assert rss_docs[0].admiralty_code == "B2"
    assert "<b>" not in rss_docs[0].content
    assert "30%" in rss_docs[0].content

    atom_docs = OSINTRSSFetcher.parse_feed_xml(SAMPLE_ATOM_XML, atom_spec)
    assert len(atom_docs) == 1
    assert atom_docs[0].admiralty_code == "A2"
    assert "VIIRS radiance" in atom_docs[0].content

    with pytest.raises(ValueError):
        RSSFeedSpec(name="Bad", url="https://example.org/bad", admiralty_code="Z9")


def test_korean_public_institution_presets_integrity() -> None:
    assert len(KOREAN_FINANCE_FEEDS) >= 5
    assert len(KOREAN_OSINT_FEEDS) >= 3
    assert len(KOREAN_PUBLIC_FEEDS) == len(KOREAN_FINANCE_FEEDS) + len(KOREAN_OSINT_FEEDS)
    assert len(ALL_DEFAULT_FEEDS) == len(KOREAN_PUBLIC_FEEDS) + len(DEFAULT_OSINT_FEEDS)

    seen_urls = set()
    for spec in ALL_DEFAULT_FEEDS:
        assert spec.url.startswith("https://"), f"Non-HTTPS feed URL: {spec.url}"
        assert spec.url not in seen_urls, f"Duplicate feed URL: {spec.url}"
        seen_urls.add(spec.url)
        if spec.domain == DomainType.OSINT.value:
            rating = evaluate_admiralty_code(spec.admiralty_code)
            assert rating.code == spec.admiralty_code
        else:
            assert spec.domain == DomainType.FINANCE.value

    names = {s.name for s in KOREAN_PUBLIC_FEEDS}
    assert "금융위원회 보도자료" in names
    assert "한국은행 보도자료" in names
    assert "통일부 보도자료" in names
    assert "외교부 보도자료" in names

    assert len(get_feed_presets("kr_public")) == len(KOREAN_PUBLIC_FEEDS)
    assert len(get_feed_presets("kr_finance")) == len(KOREAN_FINANCE_FEEDS)
    assert len(get_feed_presets("kr_osint")) == len(KOREAN_OSINT_FEEDS)
    assert len(get_feed_presets("global_osint")) == len(DEFAULT_OSINT_FEEDS)
    assert len(get_feed_presets("all")) == len(ALL_DEFAULT_FEEDS)

    with pytest.raises(ValueError):
        get_feed_presets("nonexistent_preset")


def test_korean_public_rss_domain_separation_in_rag() -> None:
    fsc_spec = KOREAN_FINANCE_FEEDS[0]
    mou_spec = KOREAN_OSINT_FEEDS[0]

    def fake_fetch(url: str, timeout: float) -> bytes:
        if "fsc.go.kr" in url:
            return SAMPLE_FSC_RSS_XML
        if "unikorea.go.kr" in url:
            return SAMPLE_MOU_RSS_XML
        raise AssertionError(f"Unexpected URL: {url}")

    fetcher = OSINTRSSFetcher(feeds=[fsc_spec, mou_spec], http_fetch=fake_fetch)
    docs, errors = fetcher.fetch(limit_per_feed=5)
    assert not errors
    assert len(docs) == 2

    rag = HybridRAG()
    rag.add_documents(docs)

    fin_hits = rag.search("스트레스 DSR 가계부채", domain=DomainType.FINANCE.value)
    assert len(fin_hits) == 1
    assert fin_hits[0][0].source == "금융위원회 보도자료"
    assert fin_hits[0][0].admiralty_code == ""

    osint_hits = rag.search("북한 경제 비공식 시장", domain=DomainType.OSINT.value)
    assert len(osint_hits) == 1
    assert osint_hits[0][0].source == "통일부 보도자료"
    assert osint_hits[0][0].admiralty_code == "A2"

    # Cross-domain isolation: finance query should not leak OSINT document
    assert rag.search("북한 비공식 시장", domain=DomainType.FINANCE.value) == []


def test_pipeline_partial_failure_dedup_and_rag_roundtrip(tmp_path: Path) -> None:
    def failing_fetch(url: str, timeout: float) -> bytes:
        raise OSError("simulated network timeout")

    dart = DARTFetcher(
        api_key="test-key",
        http_fetch=lambda u, t: json.dumps(SAMPLE_DART_JSON).encode("utf-8"),
    )
    ecos = ECOSFetcher(api_key="test-key", http_fetch=failing_fetch)
    rss = OSINTRSSFetcher(
        feeds=[RSSFeedSpec(name="Maritime RSS", url="https://example.org/rss", admiralty_code="B2")],
        http_fetch=lambda u, t: SAMPLE_RSS_XML,
    )

    pipeline = IngestionPipeline(dart=dart, ecos=ecos, osint_rss=rss)
    rag = HybridRAG()
    out_file = tmp_path / "rag_corpus.jsonl"

    report1 = pipeline.ingest_into_rag(rag, save_path=out_file)
    assert report1.added_count == 2
    assert "BOK ECOS" in report1.errors
    assert out_file.exists()

    # Running a second time should deduplicate existing doc_ids
    report2 = pipeline.ingest_into_rag(rag)
    assert report2.added_count == 0

    # Reload into a fresh HybridRAG and verify domain-filtered search
    reloaded = HybridRAG()
    assert reloaded.load_jsonl(out_file) == 2

    fin_hits = reloaded.search("삼성전자 분기보고서", domain=DomainType.FINANCE.value)
    assert len(fin_hits) == 1
    assert fin_hits[0][0].source == "OpenDART"

    osint_hits = reloaded.search("AIS congestion", domain=DomainType.OSINT.value)
    assert len(osint_hits) == 1
    assert osint_hits[0][0].admiralty_code == "B2"
