from __future__ import annotations

"""Stage-2 runner: company research + prioritization (Top 10)."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from company_ingestion import run_company_ingestion
from company_prioritizer_agent import CompanyPrioritizationOrchestrator, PrioritizationConfig
from company_research_agent import CompanyResearchConfig, CompanyResearchOrchestrator
from market_ingestion import COMPANY_CATALOG


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _candidate_pool(market_report: dict[str, Any]) -> list[dict[str, str]]:
    pool: list[dict[str, str]] = []
    seen: set[str] = set()

    for item in COMPANY_CATALOG:
        name = _safe_text(item.get("name"))
        if not name:
            continue
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        pool.append({"name": name, "category": _safe_text(item.get("company_type"))})

    research_orgs = market_report.get("research", {}).get("organizations", [])
    for item in research_orgs if isinstance(research_orgs, list) else []:
        if not isinstance(item, dict):
            continue
        name = _safe_text(item.get("name"))
        category = _safe_text(item.get("category"))
        if not name:
            continue
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        pool.append({"name": name, "category": category or "Unknown"})

    return pool


def _render_markdown(prioritization: dict[str, Any], topic: str) -> str:
    lines: list[str] = []
    lines.append("# Top 10 Company Prioritization")
    lines.append("")
    lines.append(f"Topic: {topic}")
    lines.append("")

    selected = prioritization.get("selected", [])
    for row in selected:
        lines.append(f"## Rank {row.get('rank')}: {row.get('company_name')} ({row.get('company_type')})")
        lines.append("")
        lines.append(f"- Composite score: {row.get('scoring', {}).get('composite_score_0_to_100')}")
        lines.append(f"- Gate pass: {row.get('scoring', {}).get('gate_pass')}")
        lines.append(f"- Why selected: {row.get('why_selected')}")
        lines.append(f"- Relevant consulting solution: {row.get('relevant_consulting_solution')}")
        lines.append(f"- Expected business value: {row.get('expected_business_value')}")
        lines.append(f"- Why strong potential customer: {row.get('why_strong_potential_customer')}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run stage-2 company research and prioritization")
    parser.add_argument("--market-report", default="outputs/market_research/report.json")
    parser.add_argument("--refresh-company-data", action="store_true")

    parser.add_argument("--persist-dir", default="outputs/phase4/chroma_db")
    parser.add_argument("--market-collection", default="india_auto_market_chunks")
    parser.add_argument("--company-collection", default="company_profiles_chunks")
    parser.add_argument("--company-signals", default="outputs/phase1_company/company_signals.json")
    parser.add_argument("--openai-model", default="gpt-4o-mini")
    parser.add_argument("--top-n", type=int, default=10)

    parser.add_argument("--out-dir", default="outputs/company_research")
    return parser


def main() -> None:
    args = _build_cli().parse_args()

    market_report = _load_json(Path(args.market_report))

    ingestion_result = None
    if args.refresh_company_data:
        ingestion_result = run_company_ingestion(
            phase1_company_dir=Path("outputs/phase1_company"),
            phase3_company_dir=Path("outputs/phase3_company"),
            phase4_persist_dir=Path(args.persist_dir),
            collection_name=args.company_collection,
            per_company_news_limit=4,
        )

    candidates = _candidate_pool(market_report)

    research_orchestrator = CompanyResearchOrchestrator(
        CompanyResearchConfig(
            persist_dir=Path(args.persist_dir),
            market_collection=args.market_collection,
            company_collection=args.company_collection,
            company_signals_file=Path(args.company_signals),
            openai_model=args.openai_model,
        )
    )

    profiles = research_orchestrator.run(candidates)

    prioritizer = CompanyPrioritizationOrchestrator(
        PrioritizationConfig(openai_model=args.openai_model, min_citations=2, min_confidence=0.74)
    )
    prioritization = prioritizer.prioritize(profiles=profiles, top_n=args.top_n)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    profiles_jsonl = out_dir / "company_profiles.jsonl"
    profiles_json = out_dir / "company_profiles.json"
    top_json = out_dir / "company_prioritization.json"
    top_md = out_dir / "prioritized_top10.md"
    manifest = out_dir / "run_manifest.json"

    with profiles_jsonl.open("w", encoding="utf-8") as handle:
        for row in profiles:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    with profiles_json.open("w", encoding="utf-8") as handle:
        json.dump({"generated_at": _now_iso(), "profiles": profiles}, handle, indent=2, ensure_ascii=False)

    with top_json.open("w", encoding="utf-8") as handle:
        json.dump(prioritization, handle, indent=2, ensure_ascii=False)

    top_md.write_text(
        _render_markdown(
            prioritization=prioritization,
            topic=_safe_text(market_report.get("topic", "Company Prioritization")),
        ),
        encoding="utf-8",
    )

    run_manifest = {
        "generated_at": _now_iso(),
        "market_report": args.market_report,
        "refresh_company_data": args.refresh_company_data,
        "ingestion": ingestion_result,
        "candidate_count": len(candidates),
        "profile_count": len(profiles),
        "top_n": args.top_n,
        "artifacts": {
            "profiles_jsonl": str(profiles_jsonl),
            "profiles_json": str(profiles_json),
            "prioritization_json": str(top_json),
            "prioritization_markdown": str(top_md),
        },
    }
    with manifest.open("w", encoding="utf-8") as handle:
        json.dump(run_manifest, handle, indent=2, ensure_ascii=False)

    print("Company research run complete")
    print(f"- Candidates: {len(candidates)}")
    print(f"- Profiles: {len(profiles)}")
    print(f"- Top N: {args.top_n}")
    print(f"- Output JSON: {top_json}")
    print(f"- Output Markdown: {top_md}")
    print(f"- Run manifest: {manifest}")


if __name__ == "__main__":
    main()
