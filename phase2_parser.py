from __future__ import annotations

"""Phase 2 pipeline: parse business entities from Phase 1 page artifacts.

Output is a structured entity JSON used by chunk metadata, strict retrieval,
and evaluation phases.
"""

import argparse
import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class EntityRecord:
    value: str
    page_number: int
    source_type: str
    evidence: str
    confidence: float


@dataclass
class Phase2Output:
    generated_at: str
    source_pages_file: str
    source_report_file: str | None
    entities: dict[str, list[EntityRecord]] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)


SERVICE_HEADING_PATTERN = re.compile(r"^\s*\d+\.\s+(.+?)\s*$")
# Timeline pattern catches both "Months 1-3" and generic phase markers.
TIMELINE_PATTERN = re.compile(r"\b(?:Months?\s*\d+\s*[\-\u2013]\s*\d+|\d+\s*[\-\u2013]\s*\d+\s*weeks?|Phase\s*\d+)\b", re.IGNORECASE)
CURRENCY_PATTERN = re.compile(r"(?:₹|INR|USD|\$)\s?\d[\d,]*(?:\.\d+)?", re.IGNORECASE)

PRICING_KEYWORDS = (
    "pricing",
    "quoted",
    "fee",
    "fees",
    "retainer",
    "lump-sum",
    "commercial",
    "engagement model",
    "subscription",
    "lakhs",
    "crores",
)

SERVICE_NAME_HINTS = (
    "analytics",
    "prediction",
    "intelligence",
)

NON_PRICING_CONTEXT = (
    "gdp",
    "global auto sales",
    "market",
)

APPROACH_KEYWORDS = (
    "technical approach",
    "data ingestion",
    "pipeline",
    "etl",
    "elt",
    "machine learning",
    "model",
    "visualisation",
    "alerts",
    "security",
)

SLA_KEYWORDS = (
    "sla",
    "support",
    "response",
    "availability",
    "monitoring",
)

EXCLUSION_KEYWORDS = (
    "out of scope",
    "not included",
    "does not include",
    "excluding",
    "not covered",
)

ASSUMPTION_KEYWORDS = (
    "minimum",
    "requires",
    "assumes",
    "assuming",
    "depends",
    "if available",
    "nda",
)

ENGAGEMENT_MODEL_PATTERNS = (
    (re.compile(r"fixed\s*-?\s*price\s+project", re.IGNORECASE), "Fixed-Price Project"),
    (re.compile(r"time\s*&\s*materials", re.IGNORECASE), "Time & Materials"),
    (re.compile(r"managed\s+service\s*/\s*subscription", re.IGNORECASE), "Managed Service / Subscription"),
    (re.compile(r"revenue\s*-?\s*share\s*/\s*success(?:\s*fee)?", re.IGNORECASE), "Revenue-Share / Success Fee"),
)


def _normalize_text(text: str) -> str:
    # Normalize punctuation and spacing so regex and dedupe stay stable.
    text = text.replace("\u2013", "-")
    text = text.replace("\u2014", "-")
    text = text.replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text).strip()


def _split_sentences(text: str) -> list[str]:
    chunks = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [_normalize_text(chunk) for chunk in chunks if chunk and _normalize_text(chunk)]


def _is_toc_line(line: str) -> bool:
    return bool(re.search(r"\.{4,}\s*\d+\s*$", line))


def _load_phase1_pages(pages_file: Path) -> list[dict[str, Any]]:
    if not pages_file.exists():
        raise FileNotFoundError(f"Phase 1 pages file not found: {pages_file}")

    pages: list[dict[str, Any]] = []
    with pages_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                pages.append(json.loads(line))
    return pages


def _flatten_table_rows(tables: list[Any]) -> list[str]:
    # Flatten PDF table cells into readable row strings for rule-based parsing.
    rows: list[str] = []
    for table in tables or []:
        for row in table or []:
            values = [str(cell).strip() for cell in row if cell is not None and str(cell).strip()]
            if values:
                rows.append(_normalize_text(" | ".join(values)))
    return rows


def _contains_keyword(text: str, keywords: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(keyword in lowered for keyword in keywords)


def _add_entity(
    bucket: list[EntityRecord],
    dedupe: set[tuple[str, int]],
    value: str,
    page_number: int,
    source_type: str,
    evidence: str,
    confidence: float,
) -> None:
    # Deduping by value+page avoids repeated fragments from broken PDF layout.
    clean_value = _normalize_text(value)
    clean_evidence = _normalize_text(evidence)
    key = (clean_value.lower(), page_number)

    if not clean_value or key in dedupe:
        return

    dedupe.add(key)
    bucket.append(
        EntityRecord(
            value=clean_value,
            page_number=page_number,
            source_type=source_type,
            evidence=clean_evidence,
            confidence=round(confidence, 2),
        )
    )


def extract_phase2_entities(
    pages: list[dict[str, Any]],
) -> dict[str, list[EntityRecord]]:
    # Entity buckets are intentionally explicit to support strict filtering.
    entities: dict[str, list[EntityRecord]] = {
        "services": [],
        "pricing": [],
        "delivery_approach": [],
        "timelines": [],
        "sla_terms": [],
        "exclusions": [],
        "assumptions": [],
        "engagement_models": [],
    }

    dedupe_map: dict[str, set[tuple[str, int]]] = defaultdict(set)

    for page in pages:
        # Page-level context helps avoid misclassifying TOC and unrelated text.
        page_number = int(page.get("page_number", 0))
        text = str(page.get("text", ""))
        lowered_text = text.lower()
        is_pricing_page = "pricing & engagement models" in lowered_text or "phased commercial" in lowered_text
        is_service_page = "service descriptions" in lowered_text or (
            "what we do" in lowered_text and "key capabilities" in lowered_text
        )
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        sentences = _split_sentences(text)
        table_rows = _flatten_table_rows(page.get("tables", []))

        for line in lines:
            if _is_toc_line(line):
                continue
            if not is_service_page:
                continue
            service_match = SERVICE_HEADING_PATTERN.match(line)
            if service_match:
                service_name = service_match.group(1).strip()
                if not any(hint in service_name.lower() for hint in SERVICE_NAME_HINTS):
                    continue
                _add_entity(
                    entities["services"],
                    dedupe_map["services"],
                    service_name,
                    page_number,
                    "text",
                    line,
                    0.95,
                )

        for sentence in sentences:
            if _is_toc_line(sentence):
                continue
            # Pricing extraction is conservative to reduce false positives.
            sentence_lower = sentence.lower()
            monetary_signal = bool(CURRENCY_PATTERN.search(sentence) or re.search(r"\b(?:lakhs?|crores?)\b", sentence_lower))
            pricing_signal = _contains_keyword(sentence, PRICING_KEYWORDS)
            noisy_pricing_context = any(token in sentence_lower for token in NON_PRICING_CONTEXT)

            if (is_pricing_page and pricing_signal) or (monetary_signal and pricing_signal and not noisy_pricing_context):
                _add_entity(
                    entities["pricing"],
                    dedupe_map["pricing"],
                    sentence,
                    page_number,
                    "text",
                    sentence,
                    0.8,
                )

            if _contains_keyword(sentence, APPROACH_KEYWORDS):
                _add_entity(
                    entities["delivery_approach"],
                    dedupe_map["delivery_approach"],
                    sentence,
                    page_number,
                    "text",
                    sentence,
                    0.78,
                )

            if TIMELINE_PATTERN.search(sentence):
                _add_entity(
                    entities["timelines"],
                    dedupe_map["timelines"],
                    sentence,
                    page_number,
                    "text",
                    sentence,
                    0.82,
                )

            if _contains_keyword(sentence, SLA_KEYWORDS):
                _add_entity(
                    entities["sla_terms"],
                    dedupe_map["sla_terms"],
                    sentence,
                    page_number,
                    "text",
                    sentence,
                    0.74,
                )

            if _contains_keyword(sentence, EXCLUSION_KEYWORDS):
                _add_entity(
                    entities["exclusions"],
                    dedupe_map["exclusions"],
                    sentence,
                    page_number,
                    "text",
                    sentence,
                    0.73,
                )

            if _contains_keyword(sentence, ASSUMPTION_KEYWORDS):
                _add_entity(
                    entities["assumptions"],
                    dedupe_map["assumptions"],
                    sentence,
                    page_number,
                    "text",
                    sentence,
                    0.72,
                )

        for row in table_rows:
            # Engagement models are often split across rows/cells in PDF tables.
            row_lower = row.lower()

            for pattern, canonical_model in ENGAGEMENT_MODEL_PATTERNS:
                if pattern.search(row):
                    _add_entity(
                        entities["engagement_models"],
                        dedupe_map["engagement_models"],
                        canonical_model,
                        page_number,
                        "table",
                        row,
                        0.92,
                    )

            for pattern, canonical_model in ENGAGEMENT_MODEL_PATTERNS:
                if pattern.search(text):
                    _add_entity(
                        entities["engagement_models"],
                        dedupe_map["engagement_models"],
                        canonical_model,
                        page_number,
                        "text",
                        canonical_model,
                        0.9,
                    )

            if is_pricing_page and (_contains_keyword(row, PRICING_KEYWORDS) or CURRENCY_PATTERN.search(row)):
                _add_entity(
                    entities["pricing"],
                    dedupe_map["pricing"],
                    row,
                    page_number,
                    "table",
                    row,
                    0.84,
                )

            if TIMELINE_PATTERN.search(row):
                _add_entity(
                    entities["timelines"],
                    dedupe_map["timelines"],
                    row,
                    page_number,
                    "table",
                    row,
                    0.88,
                )

            if _contains_keyword(row, SLA_KEYWORDS):
                _add_entity(
                    entities["sla_terms"],
                    dedupe_map["sla_terms"],
                    row,
                    page_number,
                    "table",
                    row,
                    0.76,
                )

    return entities


def run_phase2(
    phase1_pages_file: Path,
    output_file: Path,
    source_report_file: Path | None = None,
) -> Path:
    pages = _load_phase1_pages(phase1_pages_file)
    entities = extract_phase2_entities(pages)

    stats = {
        "total_pages": len(pages),
        "entity_counts": {k: len(v) for k, v in entities.items()},
        "pages_with_entities": sorted(
            {
                record.page_number
                for bucket in entities.values()
                for record in bucket
            }
        ),
    }

    payload = Phase2Output(
        generated_at=datetime.now(timezone.utc).isoformat(),
        source_pages_file=str(phase1_pages_file),
        source_report_file=str(source_report_file) if source_report_file else None,
        entities=entities,
        stats=stats,
    )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    serializable = asdict(payload)
    with output_file.open("w", encoding="utf-8") as handle:
        json.dump(serializable, handle, indent=2, ensure_ascii=False)

    return output_file


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 2 structured parsing from Phase 1 artifacts")
    parser.add_argument(
        "--phase1-pages",
        default="outputs/phase1/pages.jsonl",
        help="Path to Phase 1 page extraction jsonl",
    )
    parser.add_argument(
        "--phase1-report",
        default="outputs/phase1/extraction_report.json",
        help="Optional path to Phase 1 extraction report",
    )
    parser.add_argument(
        "--out-file",
        default="outputs/phase2/structured_entities.json",
        help="Phase 2 output json file",
    )
    return parser


def main() -> None:
    parser = _build_cli()
    args = parser.parse_args()

    report_path = Path(args.phase1_report)
    output_file = run_phase2(
        phase1_pages_file=Path(args.phase1_pages),
        source_report_file=report_path if report_path.exists() else None,
        output_file=Path(args.out_file),
    )

    with output_file.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    counts = payload["stats"]["entity_counts"]
    print("Phase 2 parsing complete")
    print(f"- Output: {output_file}")
    print(f"- Services: {counts['services']}")
    print(f"- Pricing: {counts['pricing']}")
    print(f"- Delivery approach: {counts['delivery_approach']}")
    print(f"- Timelines: {counts['timelines']}")
    print(f"- SLA terms: {counts['sla_terms']}")
    print(f"- Exclusions: {counts['exclusions']}")
    print(f"- Assumptions: {counts['assumptions']}")
    print(f"- Engagement models: {counts['engagement_models']}")


if __name__ == "__main__":
    main()
