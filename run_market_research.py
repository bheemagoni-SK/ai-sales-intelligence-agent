from __future__ import annotations

"""CLI entrypoint for market research pipeline using Agno orchestration."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from market_ingestion import run_market_ingestion
from market_research_agent import AgentRunConfig, MarketResearchOrchestrator


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Indian automotive market research with Agno")
    parser.add_argument("--topic", default="Research the Indian automotive industry")
    parser.add_argument("--refresh-market-data", action="store_true", help="Run market source ingestion before agent orchestration")
    parser.add_argument("--per-source-limit", type=int, default=8)

    parser.add_argument("--persist-dir", default="outputs/phase4/chroma_db")
    parser.add_argument("--handbook-collection", default="xyz_handbook_chunks")
    parser.add_argument("--market-collection", default="india_auto_market_chunks")
    parser.add_argument("--phase2-entities", default="outputs/phase2/structured_entities.json")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--min-confidence", type=float, default=0.74)
    parser.add_argument("--openai-model", default="gpt-4o-mini")

    parser.add_argument("--out-dir", default="outputs/market_research")
    return parser


def main() -> None:
    args = _build_cli().parse_args()

    ingestion_result = None
    if args.refresh_market_data:
        ingestion_result = run_market_ingestion(
            topic=args.topic,
            phase1_market_dir=Path("outputs/phase1_market"),
            phase3_market_dir=Path("outputs/phase3_market"),
            phase4_persist_dir=Path(args.persist_dir),
            collection_name=args.market_collection,
            per_source_limit=args.per_source_limit,
        )

    config = AgentRunConfig(
        persist_dir=Path(args.persist_dir),
        handbook_collection=args.handbook_collection,
        market_collection=args.market_collection,
        phase2_entities_file=Path(args.phase2_entities),
        top_k=args.top_k,
        min_confidence=args.min_confidence,
        openai_model=args.openai_model,
    )

    orchestrator = MarketResearchOrchestrator(config=config)
    report_json, report_md = orchestrator.run(topic=args.topic)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report_json_path = out_dir / "report.json"
    report_md_path = out_dir / "report.md"
    manifest_path = out_dir / "run_manifest.json"

    with report_json_path.open("w", encoding="utf-8") as handle:
        json.dump(report_json, handle, indent=2, ensure_ascii=False)

    report_md_path.write_text(report_md, encoding="utf-8")

    manifest = {
        "generated_at": _now_iso(),
        "topic": args.topic,
        "refresh_market_data": args.refresh_market_data,
        "ingestion": ingestion_result,
        "settings": {
            "persist_dir": args.persist_dir,
            "handbook_collection": args.handbook_collection,
            "market_collection": args.market_collection,
            "phase2_entities": args.phase2_entities,
            "top_k": args.top_k,
            "min_confidence": args.min_confidence,
            "openai_model": args.openai_model,
            "per_source_limit": args.per_source_limit,
        },
        "artifacts": {
            "report_json": str(report_json_path),
            "report_md": str(report_md_path),
        },
    }
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)

    print("Market research run complete")
    print(f"- Topic: {args.topic}")
    print(f"- Refresh market data: {args.refresh_market_data}")
    print(f"- Report JSON: {report_json_path}")
    print(f"- Report Markdown: {report_md_path}")
    print(f"- Run manifest: {manifest_path}")


if __name__ == "__main__":
    main()
