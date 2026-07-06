from __future__ import annotations

"""Company-level ingestion and indexing for stage-2 research."""

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yfinance as yf
from ddgs import DDGS

from market_ingestion import COMPANY_CATALOG, TICKER_ALIASES
from phase4_indexer import index_chunks


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _norm(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).strip().split())


def _hash(*parts: str) -> str:
    material = "||".join(parts)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


def _safe_float(value: Any) -> float | None:
    try:
        out = float(value)
        if math.isnan(out) or math.isinf(out):
            return None
        return out
    except (TypeError, ValueError):
        return None


def _history_with_fallback(primary_ticker: str, period: str) -> tuple[Any, str | None]:
    tickers = [primary_ticker] + TICKER_ALIASES.get(primary_ticker, [])
    for ticker in tickers:
        try:
            history = yf.Ticker(ticker).history(period=period)
            if history is not None and not history.empty:
                return history, ticker
        except Exception:  # noqa: BLE001
            continue
    return None, None


def collect_company_signals(period: str = "6mo") -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    signals: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    for company in COMPANY_CATALOG:
        primary_ticker = company["ticker"]
        history, resolved_ticker = _history_with_fallback(primary_ticker=primary_ticker, period=period)
        if history is None or resolved_ticker is None:
            skipped.append(
                {
                    "company_name": company["name"],
                    "ticker": primary_ticker,
                    "reason": "no_market_data",
                }
            )
            continue

        close_start = _safe_float(history["Close"].iloc[0])
        close_end = _safe_float(history["Close"].iloc[-1])
        volume_avg = _safe_float(history["Volume"].mean())

        percent_change = None
        if close_start is not None and close_end is not None and close_start != 0:
            percent_change = round(((close_end - close_start) / close_start) * 100, 2)

        if percent_change is None:
            signal = "unknown"
        elif percent_change >= 2:
            signal = "positive_momentum"
        elif percent_change <= -2:
            signal = "negative_momentum"
        else:
            signal = "neutral_momentum"

        signals.append(
            {
                "company_name": company["name"],
                "company_type": company["company_type"],
                "ticker": resolved_ticker,
                "ticker_primary": primary_ticker,
                "period": period,
                "close_start": close_start,
                "close_end": close_end,
                "percent_change": percent_change,
                "avg_volume": round(volume_avg, 2) if volume_avg is not None else None,
                "signal": signal,
                "source": "yfinance",
                "used_fallback_ticker": resolved_ticker != primary_ticker,
                "fetched_at": _now_iso(),
            }
        )

    return signals, skipped


def collect_company_news_snippets(companies: list[dict[str, Any]], per_company_limit: int = 4) -> list[dict[str, Any]]:
    snippets: list[dict[str, Any]] = []
    with DDGS() as ddgs:
        for company in companies:
            company_name = str(company.get("name", "")).strip()
            if not company_name:
                continue

            query = f"{company_name} India automotive recent news"
            try:
                results = list(ddgs.text(query, max_results=per_company_limit))
            except Exception:  # noqa: BLE001
                continue

            for item in results:
                title = _norm(item.get("title", ""))
                url = _norm(item.get("href", ""))
                body = _norm(item.get("body", ""))
                if not title or not url:
                    continue
                snippets.append(
                    {
                        "company_name": company_name,
                        "title": title,
                        "url": url,
                        "snippet": body,
                        "fetched_at": _now_iso(),
                    }
                )

    return snippets


def build_company_chunks(signals: list[dict[str, Any]], news_snippets: list[dict[str, Any]], doc_id: str = "company_profiles_v1") -> list[dict[str, Any]]:
    news_by_company: dict[str, list[dict[str, Any]]] = {}
    for row in news_snippets:
        company = str(row.get("company_name", "")).strip()
        news_by_company.setdefault(company, []).append(row)

    chunks: list[dict[str, Any]] = []
    idx = 1
    for signal in signals:
        company_name = str(signal.get("company_name", "")).strip()
        company_type = str(signal.get("company_type", "Unknown")).strip()
        pct = signal.get("percent_change")
        momentum = str(signal.get("signal", "unknown"))
        avg_volume = signal.get("avg_volume")

        base_text = (
            f"Company: {company_name}. Type: {company_type}. "
            f"Financial momentum: {momentum}. Percent change over {signal.get('period')}: {pct}. "
            f"Average trading volume: {avg_volume}."
        )

        news_lines = []
        for item in news_by_company.get(company_name, [])[:4]:
            news_lines.append(f"{item.get('title')} ({item.get('url')})")

        if news_lines:
            base_text += " Recent news: " + " | ".join(news_lines)

        content = _norm(base_text)
        if not content:
            continue

        chunk = {
            "chunk_id": f"{doc_id}_c{idx:05d}",
            "doc_id": doc_id,
            "content": content,
            "content_type": "text",
            "section": "company_profile",
            "subsection": company_type.lower().replace(" ", "_"),
            "page_start": 0,
            "page_end": 0,
            "citation_anchor": f"company:{company_name}",
            "has_tables": False,
            "table_count": 0,
            "chunk_length_chars": len(content),
            "source_hash": _hash(company_name, str(signal.get("ticker", ""))),
            "confidence": 0.84,
            "entity_tags": sorted(
                set(
                    [
                        "company_profile",
                        company_type.lower().replace(" ", "_"),
                        company_name.lower().replace(" ", "_"),
                        str(signal.get("signal", "unknown")),
                    ]
                )
            ),
            "company_name": company_name,
            "company_type": company_type,
            "ticker": signal.get("ticker", ""),
            "percent_change": signal.get("percent_change"),
            "avg_volume": signal.get("avg_volume"),
            "fetched_at": signal.get("fetched_at"),
        }
        chunks.append(chunk)
        idx += 1

    return chunks


def run_company_ingestion(
    phase1_company_dir: Path,
    phase3_company_dir: Path,
    phase4_persist_dir: Path,
    collection_name: str,
    per_company_news_limit: int,
) -> dict[str, Any]:
    phase1_company_dir.mkdir(parents=True, exist_ok=True)
    phase3_company_dir.mkdir(parents=True, exist_ok=True)

    signals, signal_skipped = collect_company_signals(period="6mo")
    news_snippets = collect_company_news_snippets(COMPANY_CATALOG, per_company_limit=per_company_news_limit)
    chunks = build_company_chunks(signals=signals, news_snippets=news_snippets)

    signals_path = phase1_company_dir / "company_signals.json"
    news_path = phase1_company_dir / "company_news.json"
    report_path = phase1_company_dir / "company_ingestion_report.json"

    with signals_path.open("w", encoding="utf-8") as handle:
        json.dump(signals, handle, indent=2, ensure_ascii=False, allow_nan=False)

    with news_path.open("w", encoding="utf-8") as handle:
        json.dump(news_snippets, handle, indent=2, ensure_ascii=False)

    chunks_path = phase3_company_dir / "company_chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    index_report = index_chunks(
        chunks_file=chunks_path,
        persist_dir=phase4_persist_dir,
        collection_name=collection_name,
    )

    report = {
        "generated_at": _now_iso(),
        "signals": len(signals),
        "signals_skipped": len(signal_skipped),
        "signals_skipped_details": signal_skipped,
        "news_snippets": len(news_snippets),
        "chunks": len(chunks),
        "collection": collection_name,
        "index_report": index_report,
    }

    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    return {
        "signals_file": str(signals_path),
        "news_file": str(news_path),
        "chunks_file": str(chunks_path),
        "report_file": str(report_path),
        "index_report": index_report,
    }


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Company ingestion and indexing")
    parser.add_argument("--phase1-company-dir", default="outputs/phase1_company")
    parser.add_argument("--phase3-company-dir", default="outputs/phase3_company")
    parser.add_argument("--phase4-persist-dir", default="outputs/phase4/chroma_db")
    parser.add_argument("--collection", default="company_profiles_chunks")
    parser.add_argument("--per-company-news-limit", type=int, default=4)
    parser.add_argument("--out-file", default="outputs/phase4/company_index_report.json")
    return parser


def main() -> None:
    args = _build_cli().parse_args()

    result = run_company_ingestion(
        phase1_company_dir=Path(args.phase1_company_dir),
        phase3_company_dir=Path(args.phase3_company_dir),
        phase4_persist_dir=Path(args.phase4_persist_dir),
        collection_name=args.collection,
        per_company_news_limit=args.per_company_news_limit,
    )

    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)

    print("Company ingestion complete")
    print(f"- Signals: {result['signals_file']}")
    print(f"- Chunks: {result['chunks_file']}")
    print(f"- Collection: {result['index_report']['collection_name']}")
    print(f"- Output: {out_file}")


if __name__ == "__main__":
    main()
