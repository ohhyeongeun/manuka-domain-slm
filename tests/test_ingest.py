"""Offline unit tests for OpenDART, BOK ECOS, and OSINT RSS/Atom ingestion pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from manuka_domain.config import DomainType
from manuka_domain.ingest import (
    DARTFetcher,
    ECOSFetcher,
    ECOSSeriesSpec,
    IngestionPipeline,
    OSINTRSSFetcher,
    RSSFeedSpec,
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
