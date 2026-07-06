from __future__ import annotations

"""Phase 6 pipeline: evaluate strict RAG behavior against a golden query set."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from phase5_answerer import run_phase5


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _contains_all_terms(text: str, required_terms: list[str]) -> bool:
    # Simple containment works well for deterministic report scoring.
    lowered = text.lower()
    return all(term.lower() in lowered for term in required_terms)


def _citation_page_match(citations: list[dict[str, Any]], expected_pages: list[int]) -> bool:
    # Accept if any citation overlaps the expected page set.
    if not expected_pages:
        return True
    page_set = set(expected_pages)
    for citation in citations:
        page_start = int(citation.get("page_start", 0))
        page_end = int(citation.get("page_end", page_start))
        for page in range(page_start, page_end + 1):
            if page in page_set:
                return True
    return False


def evaluate_case(
    case: dict[str, Any],
    persist_dir: Path,
    collection: str,
    phase2_entities: Path,
    use_openai: bool,
    openai_model: str,
    env_file: Path,
) -> dict[str, Any]:
    # Reuse the same Phase 5 execution path the app uses in production.
    result = run_phase5(
        query_text=case["query"],
        persist_dir=persist_dir,
        collection_name=collection,
        phase2_entities_file=phase2_entities,
        top_k=int(case.get("top_k", 5)),
        min_confidence=float(case.get("min_confidence", 0.85)),
        strict_mode=bool(case.get("strict_mode", True)),
        use_openai=use_openai,
        openai_model=openai_model,
        env_file=env_file,
    )

    response = result.get("response", {})
    retrieval = result.get("retrieval", {})

    expected_status = case.get("expected_status")
    expected_entity_filter = case.get("expected_entity_filter")
    min_citations = int(case.get("min_citations", 0))
    required_terms = case.get("required_terms", [])
    expected_pages = case.get("expected_pages", [])

    citations = response.get("citations", [])
    answer_text = str(response.get("answer", ""))
    structured_text = json.dumps(response.get("structured_answer", {}), ensure_ascii=False)
    searchable_text = f"{answer_text}\n{structured_text}"

    checks = {
        # Each check maps to one evaluation criterion in the summary report.
        "status_match": response.get("status") == expected_status,
        "entity_filter_match": True,
        "citation_min_match": len(citations) >= min_citations,
        "required_terms_match": True,
        "citation_page_match": True,
        "abstain_reason_present": True,
    }

    if expected_entity_filter is not None:
        checks["entity_filter_match"] = retrieval.get("entity_filter") == expected_entity_filter

    if required_terms:
        checks["required_terms_match"] = _contains_all_terms(searchable_text, required_terms)

    if expected_pages:
        checks["citation_page_match"] = _citation_page_match(citations, expected_pages)

    if expected_status == "abstain":
        checks["abstain_reason_present"] = bool(response.get("reason")) or bool(retrieval.get("abstain_reason"))

    # Relax citation checks for abstain cases.
    if expected_status == "abstain":
        checks["citation_min_match"] = True
        checks["citation_page_match"] = True
        checks["required_terms_match"] = True

    passed = all(checks.values())

    return {
        "id": case.get("id"),
        "query": case.get("query"),
        "expected_status": expected_status,
        "actual_status": response.get("status"),
        "expected_entity_filter": expected_entity_filter,
        "actual_entity_filter": retrieval.get("entity_filter"),
        "citation_count": len(citations),
        "checks": checks,
        "passed": passed,
        "result": result,
    }


def build_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    # Aggregate pass/fail counts so the evaluation can be reviewed quickly.
    total = len(results)
    passed = sum(1 for item in results if item.get("passed"))
    failed = total - passed

    by_expected_status: dict[str, int] = {}
    by_actual_status: dict[str, int] = {}
    for item in results:
        by_expected_status[item["expected_status"]] = by_expected_status.get(item["expected_status"], 0) + 1
        by_actual_status[item["actual_status"]] = by_actual_status.get(item["actual_status"], 0) + 1

    check_totals: dict[str, dict[str, int]] = {}
    for item in results:
        for check_name, value in item.get("checks", {}).items():
            if check_name not in check_totals:
                check_totals[check_name] = {"pass": 0, "fail": 0}
            if value:
                check_totals[check_name]["pass"] += 1
            else:
                check_totals[check_name]["fail"] += 1

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_cases": total,
        "passed_cases": passed,
        "failed_cases": failed,
        "pass_rate": round((passed / total) * 100, 2) if total else 0,
        "expected_status_distribution": by_expected_status,
        "actual_status_distribution": by_actual_status,
        "check_totals": check_totals,
        "failed_case_ids": [item.get("id") for item in results if not item.get("passed")],
    }


def write_summary_markdown(summary: dict[str, Any], results: list[dict[str, Any]], out_file: Path) -> None:
    # Markdown summary is meant for humans; JSON summary is for machines.
    lines: list[str] = []
    lines.append("# Phase 6 Evaluation Summary")
    lines.append("")
    lines.append(f"Generated At: {summary['generated_at']}")
    lines.append(f"Total Cases: {summary['total_cases']}")
    lines.append(f"Passed Cases: {summary['passed_cases']}")
    lines.append(f"Failed Cases: {summary['failed_cases']}")
    lines.append(f"Pass Rate: {summary['pass_rate']}%")
    lines.append("")
    lines.append("## Check Totals")
    lines.append("")
    for check_name, totals in summary.get("check_totals", {}).items():
        lines.append(f"- {check_name}: pass={totals['pass']}, fail={totals['fail']}")
    lines.append("")
    lines.append("## Failed Cases")
    lines.append("")

    failed_items = [item for item in results if not item.get("passed")]
    if not failed_items:
        lines.append("- None")
    else:
        for item in failed_items:
            lines.append(f"- {item.get('id')}: expected={item.get('expected_status')}, actual={item.get('actual_status')}")
            failed_checks = [k for k, v in item.get("checks", {}).items() if not v]
            if failed_checks:
                lines.append(f"  failed_checks={', '.join(failed_checks)}")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(lines), encoding="utf-8")


def run_evaluation(
    golden_file: Path,
    out_results: Path,
    out_summary_json: Path,
    out_summary_md: Path,
    persist_dir: Path,
    collection: str,
    phase2_entities: Path,
    use_openai: bool,
    openai_model: str,
    env_file: Path,
) -> tuple[Path, Path, Path]:
    # Execute each golden query and collect both raw and summarized outputs.
    golden_cases = _load_json(golden_file)

    results: list[dict[str, Any]] = []
    for case in golden_cases:
        results.append(
            evaluate_case(
                case=case,
                persist_dir=persist_dir,
                collection=collection,
                phase2_entities=phase2_entities,
                use_openai=use_openai,
                openai_model=openai_model,
                env_file=env_file,
            )
        )

    summary = build_summary(results)

    out_results.parent.mkdir(parents=True, exist_ok=True)
    out_summary_json.parent.mkdir(parents=True, exist_ok=True)

    with out_results.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    with out_summary_json.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    write_summary_markdown(summary, results, out_summary_md)

    return out_results, out_summary_json, out_summary_md


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 6 evaluator for strict RAG answers")
    parser.add_argument("--golden-file", default="outputs/phase6/golden_queries.json")
    parser.add_argument("--out-results", default="outputs/phase6/eval_results.json")
    parser.add_argument("--out-summary-json", default="outputs/phase6/eval_summary.json")
    parser.add_argument("--out-summary-md", default="outputs/phase6/eval_summary.md")
    parser.add_argument("--persist-dir", default="outputs/phase4/chroma_db")
    parser.add_argument("--collection", default="xyz_handbook_chunks")
    parser.add_argument("--phase2-entities", default="outputs/phase2/structured_entities.json")
    parser.add_argument("--use-openai", action="store_true")
    parser.add_argument("--openai-model", default="gpt-4o-mini")
    parser.add_argument("--env-file", default=".env")
    return parser


def main() -> None:
    args = _build_cli().parse_args()

    out_results, out_summary_json, out_summary_md = run_evaluation(
        golden_file=Path(args.golden_file),
        out_results=Path(args.out_results),
        out_summary_json=Path(args.out_summary_json),
        out_summary_md=Path(args.out_summary_md),
        persist_dir=Path(args.persist_dir),
        collection=args.collection,
        phase2_entities=Path(args.phase2_entities),
        use_openai=args.use_openai,
        openai_model=args.openai_model,
        env_file=Path(args.env_file),
    )

    summary = _load_json(Path(args.out_summary_json))
    print("Phase 6 evaluation complete")
    print(f"- Total cases: {summary['total_cases']}")
    print(f"- Passed: {summary['passed_cases']}")
    print(f"- Failed: {summary['failed_cases']}")
    print(f"- Pass rate: {summary['pass_rate']}%")
    print(f"- Results: {out_results}")
    print(f"- Summary JSON: {out_summary_json}")
    print(f"- Summary MD: {out_summary_md}")


if __name__ == "__main__":
    main()
