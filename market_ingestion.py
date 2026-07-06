from __future__ import annotations

"""Market ingestion pipeline for Indian automotive research.

This module only ingests metadata/snippets from search/news sources and market
signals from yfinance. It does not scrape blocked or paywalled pages.
"""

import argparse
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yfinance as yf
from ddgs import DDGS

from phase4_indexer import index_chunks

SOURCE_CONFIGS: list[dict[str, str]] = [
    {"name": "NSE India", "domain": "nseindia.com", "category": "financial"},
    {"name": "BSE India", "domain": "bseindia.com", "category": "financial"},
    {"name": "Moneycontrol", "domain": "moneycontrol.com", "category": "financial"},
    {"name": "Screener", "domain": "screener.in", "category": "financial"},
    {"name": "IBEF", "domain": "ibef.org", "category": "industry"},
    {"name": "SIAM", "domain": "siam.in", "category": "industry"},
    {"name": "ACMA", "domain": "acma.in", "category": "industry"},
    {"name": "Economic Times Auto", "domain": "economictimes.indiatimes.com", "category": "news"},
    {"name": "Autocar Professional", "domain": "autocarpro.in", "category": "news"},
    {"name": "Google News", "domain": "news.google.com", "category": "news"},
]

COMPANY_CATALOG: list[dict[str, str]] = [
    {"name": "Maruti Suzuki", "ticker": "MARUTI.NS", "company_type": "OEM"},
    {"name": "Tata Motors", "ticker": "TATAMOTORS.NS", "company_type": "OEM"},
    {"name": "Mahindra & Mahindra", "ticker": "M&M.NS", "company_type": "OEM"},
    {"name": "Ashok Leyland", "ticker": "ASHOKLEY.NS", "company_type": "OEM"},
    {"name": "Bajaj Auto", "ticker": "BAJAJ-AUTO.NS", "company_type": "OEM"},
    {"name": "Eicher Motors", "ticker": "EICHERMOT.NS", "company_type": "OEM"},
    {"name": "TVS Motor", "ticker": "TVSMOTOR.NS", "company_type": "OEM"},
    {"name": "Bosch", "ticker": "BOSCHLTD.NS", "company_type": "Tier-1 Supplier"},
    {"name": "Motherson", "ticker": "MOTHERSON.NS", "company_type": "Tier-1 Supplier"},
    {"name": "Bharat Forge", "ticker": "BHARATFORG.NS", "company_type": "Component Manufacturer"},
    {"name": "Sona BLW", "ticker": "SONACOMS.NS", "company_type": "Component Manufacturer"},
    {"name": "UNO Minda", "ticker": "UNOMINDA.NS", "company_type": "Component Manufacturer"},
    {"name": "Exide Industries", "ticker": "EXIDEIND.NS", "company_type": "Component Manufacturer"},
    {"name": "Amara Raja", "ticker": "ARE&M.NS", "company_type": "Component Manufacturer"},
]

TICKER_ALIASES: dict[str, list[str]] = {
    "TATAMOTORS.NS": ["TATAMTRDVR.NS", "500570.BO"],
    "M&M.NS": ["500520.BO"],
    "ARE&M.NS": ["AMARAJABAT.NS", "500008.BO"],
    "MOTHERSON.NS": ["MOTHERSUMI.NS", "517334.BO"],
}


@dataclass
class MarketRecord:
    record_id: str
    source_name: str
    source_domain: str
    source_category: str
    source_tier: str
    title: str
    url: str
    snippet: str
    published: str | None
    company_name: str | None
    company_type: str | None
    topic_tags: list[str]
    access_level: str
    compliance_status: str
    fetched_at: str


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _norm(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "")
    return text.strip()


def _hash(*parts: str) -> str:
    material = "||".join(parts)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


def _guess_company(snippet: str, title: str) -> tuple[str | None, str | None]:
    combined = f"{title} {snippet}".lower()
    for company in COMPANY_CATALOG:
        if company["name"].lower() in combined:
            return company["name"], company["company_type"]
    return None, None


def _topic_tags(text: str) -> list[str]:
    lowered = text.lower()
    tags: list[str] = []
    keys = {
        "ev": ("ev", "electric", "battery"),
        "policy": ("policy", "regulation", "fame", "pli"),
        "exports": ("export", "overseas"),
        "demand": ("sales", "demand", "volume"),
        "margin": ("margin", "ebitda", "profit"),
        "capacity": ("capacity", "plant", "manufacturing"),
    }
    for tag, hints in keys.items():
        if any(hint in lowered for hint in hints):
            tags.append(tag)
    if not tags:
        tags.append("market_analysis")
    return tags


def _extract_domain(url: str) -> str:
    parsed = urlparse(url)
    return parsed.netloc.lower().replace("www.", "")


def _source_tier(category: str) -> str:
    if category in {"financial", "industry"}:
        return "Tier1"
    return "Tier2"


def collect_web_records(topic: str, per_source_limit: int = 8) -> tuple[list[MarketRecord], list[dict[str, str]]]:
    records: list[MarketRecord] = []
    skipped: list[dict[str, str]] = []

    with DDGS() as ddgs:
        for source in SOURCE_CONFIGS:
            query = f"{topic} site:{source['domain']}"
            try:
                results = list(ddgs.text(query, max_results=per_source_limit))
            except Exception as exc:  # noqa: BLE001
                skipped.append(
                    {
                        "source": source["name"],
                        "reason": f"search_failed:{type(exc).__name__}",
                        "query": query,
                    }
                )
                continue

            if not results:
                skipped.append(
                    {
                        "source": source["name"],
                        "reason": "no_results",
                        "query": query,
                    }
                )
                continue

            for item in results:
                url = _norm(str(item.get("href", "")))
                title = _norm(str(item.get("title", "")))
                body = _norm(str(item.get("body", "")))
                if not url or not title:
                    continue

                actual_domain = _extract_domain(url)
                if source["domain"] not in actual_domain:
                    # Strict source policy: keep only exact source-family matches.
                    skipped.append(
                        {
                            "source": source["name"],
                            "reason": "domain_mismatch",
                            "url": url,
                        }
                    )
                    continue

                company_name, company_type = _guess_company(body, title)
                tags = _topic_tags(f"{title} {body}")

                rec = MarketRecord(
                    record_id=_hash(source["name"], url),
                    source_name=source["name"],
                    source_domain=actual_domain,
                    source_category=source["category"],
                    source_tier=_source_tier(source["category"]),
                    title=title,
                    url=url,
                    snippet=body,
                    published=None,
                    company_name=company_name,
                    company_type=company_type,
                    topic_tags=tags,
                    access_level="Public metadata/search snippet",
                    compliance_status="compliant",
                    fetched_at=_now_iso(),
                )
                records.append(rec)

    deduped: dict[str, MarketRecord] = {}
    for rec in records:
        deduped[rec.record_id] = rec
    return list(deduped.values()), skipped


def _history_for_ticker_with_fallback(primary_ticker: str, period: str) -> tuple[Any, str | None]:
    candidates = [primary_ticker] + TICKER_ALIASES.get(primary_ticker, [])
    for ticker in candidates:
        try:
            history = yf.Ticker(ticker).history(period=period)
            if not history.empty:
                return history, ticker
        except Exception:  # noqa: BLE001
            continue
    return None, None


def collect_market_signals(period: str = "1mo") -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    signals: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for company in COMPANY_CATALOG:
        primary_ticker = company["ticker"]
        try:
            history, resolved_ticker = _history_for_ticker_with_fallback(primary_ticker=primary_ticker, period=period)
            if history is None or resolved_ticker is None:
                skipped.append(
                    {
                        "company_name": company["name"],
                        "ticker": primary_ticker,
                        "reason": "no_market_data",
                    }
                )
                continue

            close_first = float(history["Close"].iloc[0])
            close_last = float(history["Close"].iloc[-1])
            pct_change = round(((close_last - close_first) / max(close_first, 0.0001)) * 100, 2)

            signals.append(
                {
                    "company_name": company["name"],
                    "company_type": company["company_type"],
                    "ticker": resolved_ticker,
                    "ticker_primary": primary_ticker,
                    "period": period,
                    "close_start": round(close_first, 2),
                    "close_end": round(close_last, 2),
                    "percent_change": pct_change,
                    "signal": "positive_momentum" if pct_change > 0 else "negative_momentum",
                    "source": "yfinance",
                    "used_fallback_ticker": resolved_ticker != primary_ticker,
                    "fetched_at": _now_iso(),
                }
            )
        except Exception:  # noqa: BLE001
            skipped.append(
                {
                    "company_name": company["name"],
                    "ticker": primary_ticker,
                    "reason": "signal_exception",
                }
            )
            continue
    return signals, skipped


def write_phase1_market_artifacts(
    records: list[MarketRecord],
    signals: list[dict[str, Any]],
    skipped: list[dict[str, str]],
    signal_skipped: list[dict[str, str]],
    out_dir: Path,
) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / "market_records.jsonl"
    signals_path = out_dir / "market_signals.json"
    report_path = out_dir / "fetch_report.json"

    with records_path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")

    with signals_path.open("w", encoding="utf-8") as handle:
        json.dump(signals, handle, indent=2, ensure_ascii=False)

    report = {
        "generated_at": _now_iso(),
        "records": len(records),
        "signals": len(signals),
        "skipped": len(skipped),
        "skipped_details": skipped,
        "signals_skipped": len(signal_skipped),
        "signals_skipped_details": signal_skipped,
        "sources": sorted({rec.source_name for rec in records}),
    }
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    return records_path, signals_path, report_path


def _market_section(rec: MarketRecord) -> str:
    if rec.source_category == "financial":
        return "company_performance"
    if rec.source_category == "industry":
        return "industry_trends"
    return "market_news"


def build_market_chunks(records: list[MarketRecord], doc_id: str = "india_auto_market_v1") -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for idx, rec in enumerate(records, start=1):
        content = _norm(f"{rec.title}. {rec.snippet}")
        if not content:
            continue

        entity_tags = ["market_analysis"]
        entity_tags.extend(rec.topic_tags)
        if rec.company_type:
            entity_tags.append(rec.company_type.lower().replace(" ", "_"))

        chunk = {
            "chunk_id": f"{doc_id}_c{idx:05d}",
            "doc_id": doc_id,
            "content": content,
            "content_type": "text",
            "section": _market_section(rec),
            "subsection": rec.source_name.lower().replace(" ", "_"),
            "page_start": 0,
            "page_end": 0,
            "citation_anchor": rec.url,
            "has_tables": False,
            "table_count": 0,
            "chunk_length_chars": len(content),
            "source_hash": _hash(rec.url, rec.title),
            "confidence": 0.78 if rec.source_tier == "Tier2" else 0.88,
            "entity_tags": sorted(set(entity_tags)),
            "source_name": rec.source_name,
            "source_category": rec.source_category,
            "source_tier": rec.source_tier,
            "company_name": rec.company_name or "",
            "company_type": rec.company_type or "",
            "published": rec.published or "",
            "fetched_at": rec.fetched_at,
        }
        chunks.append(chunk)
    return chunks


def write_market_chunk_artifacts(chunks: list[dict[str, Any]], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks_path = out_dir / "chunks.jsonl"
    report_path = out_dir / "chunk_report.json"

    with chunks_path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    section_counts: dict[str, int] = {}
    for chunk in chunks:
        section = str(chunk.get("section", "general"))
        section_counts[section] = section_counts.get(section, 0) + 1

    report = {
        "generated_at": _now_iso(),
        "total_chunks": len(chunks),
        "sections": section_counts,
        "avg_chunk_chars": round(sum(int(c.get("chunk_length_chars", 0)) for c in chunks) / max(len(chunks), 1), 2),
    }

    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    return chunks_path, report_path


def run_market_ingestion(
    topic: str,
    phase1_market_dir: Path,
    phase3_market_dir: Path,
    phase4_persist_dir: Path,
    collection_name: str,
    per_source_limit: int,
) -> dict[str, Any]:
    records, skipped = collect_web_records(topic=topic, per_source_limit=per_source_limit)
    signals, signal_skipped = collect_market_signals(period="1mo")
    records_path, signals_path, fetch_report_path = write_phase1_market_artifacts(records, signals, skipped, signal_skipped, phase1_market_dir)

    chunks = build_market_chunks(records=records)
    chunks_path, chunk_report_path = write_market_chunk_artifacts(chunks, phase3_market_dir)

    index_report = index_chunks(
        chunks_file=chunks_path,
        persist_dir=phase4_persist_dir,
        collection_name=collection_name,
    )

    return {
        "topic": topic,
        "phase1_records_file": str(records_path),
        "phase1_signals_file": str(signals_path),
        "phase1_report_file": str(fetch_report_path),
        "phase3_chunks_file": str(chunks_path),
        "phase3_report_file": str(chunk_report_path),
        "phase4_index_report": index_report,
    }


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Market source ingestion + chunk/index pipeline")
    parser.add_argument("--topic", default="Indian automotive industry market trends")
    parser.add_argument("--per-source-limit", type=int, default=8)
    parser.add_argument("--phase1-market-dir", default="outputs/phase1_market")
    parser.add_argument("--phase3-market-dir", default="outputs/phase3_market")
    parser.add_argument("--phase4-persist-dir", default="outputs/phase4/chroma_db")
    parser.add_argument("--collection", default="india_auto_market_chunks")
    parser.add_argument("--out-file", default="outputs/phase4/market_index_report.json")
    return parser


def main() -> None:
    args = _build_cli().parse_args()

    result = run_market_ingestion(
        topic=args.topic,
        phase1_market_dir=Path(args.phase1_market_dir),
        phase3_market_dir=Path(args.phase3_market_dir),
        phase4_persist_dir=Path(args.phase4_persist_dir),
        collection_name=args.collection,
        per_source_limit=args.per_source_limit,
    )

    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)

    print("Market ingestion complete")
    print(f"- Topic: {result['topic']}")
    print(f"- Records: {result['phase1_records_file']}")
    print(f"- Chunks: {result['phase3_chunks_file']}")
    print(f"- Collection: {result['phase4_index_report']['collection_name']}")
    print(f"- Output: {out_file}")


if __name__ == "__main__":
    main()
