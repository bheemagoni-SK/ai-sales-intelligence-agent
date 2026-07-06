from __future__ import annotations

"""Phase 3 pipeline: build retrieval-ready chunks with rich metadata.

This phase applies hybrid chunking (text + tables), removes noise, and emits
citation anchors used in strict answer generation.
"""

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


HEADER_NOISE = "automotive analytics solutions confidential"
# Section rules provide deterministic routing for metadata-first retrieval.
SECTION_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("executive_summary", ("executive summary",)),
    ("company_overview", ("company overview", "market context")),
    ("service_descriptions", ("service descriptions", "what we do", "key capabilities")),
    ("data_requirements", ("data requirements", "data source")),
    ("technical_approach", ("technical approach", "data ingestion & lake", "analytics & machine learning")),
    ("implementation_roadmap", ("implementation roadmap", "phase 1", "phase 2", "phase 3")),
    ("pricing_and_engagement", ("pricing & engagement models", "engagement model", "custom-quoted")),
    ("case_study", ("avoids seven-figure", "saved in six months")),
    ("sample_outreach", ("sample outreach materials", "one-pager highlights")),
    ("faq", ("frequently asked questions",)),
    ("contact_next_steps", ("contact & next steps", "initial call", "discovery workshop")),
]

SUBSECTION_HINTS: list[str] = [
    "what we do",
    "key capabilities",
    "business value",
    "deliverables",
    "technical approach",
    "pricing & engagement models",
    "implementation roadmap",
    "frequently asked questions",
]


@dataclass
class ChunkRecord:
    chunk_id: str
    doc_id: str
    content: str
    content_type: str
    section: str
    subsection: str | None
    page_start: int
    page_end: int
    citation_anchor: str
    has_tables: bool
    table_count: int
    chunk_length_chars: int
    source_hash: str
    entity_tags: list[str]
    confidence: float


def _normalize(text: str) -> str:
    # Fix common mojibake and normalize whitespace from PDF extraction artifacts.
    text = text.replace("\u2013", "-")
    text = text.replace("\u2014", "-")
    text = text.replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u00a0", " ")
    text = text.replace("â€¢", "- ")
    text = text.replace("â€”", "-")
    text = text.replace("â€“", "-")
    text = text.replace("â€”,", "-")
    text = text.replace("â€”,", "-")
    text = text.replace("â€", "")
    text = text.replace("â", "")
    return re.sub(r"\s+", " ", text).strip()


def _is_noise_line(line: str) -> bool:
    # Remove repetitive headers/footers/TOC trails before chunk construction.
    clean = _normalize(line).lower()
    if not clean:
        return True
    if clean == HEADER_NOISE:
        return True
    if "table of contents" in clean:
        return True
    if re.search(r"^©\s*\d{4}.*page\s*\d+", clean):
        return True
    if re.search(r"all rights reserved\.?(?:\s*page\s*\d+)?$", clean):
        return True
    if re.search(r"\.{4,}\s*\d+\s*$", clean):
        return True
    return False


def _is_low_value_content(text: str) -> bool:
    # Guard against tiny, low-information fragments becoming standalone chunks.
    clean = _normalize(text).lower()
    if not clean:
        return True
    if "table of contents" in clean:
        return True
    if len(clean) < 120 and re.search(r"^©\s*\d{4}|all rights reserved|^page\s*\d+", clean):
        return True
    alpha_count = sum(1 for c in clean if c.isalpha())
    return alpha_count < 40


def _split_sentences(text: str) -> list[str]:
    raw = re.split(r"(?<=[.!?])\s+", text)
    return [_normalize(x) for x in raw if _normalize(x)]


def _guess_section(page_text: str, fallback: str) -> str:
    # Keep prior section as fallback to preserve continuity across related pages.
    lowered = page_text.lower()
    for section, keywords in SECTION_RULES:
        if any(keyword in lowered for keyword in keywords):
            return section
    return fallback


def _guess_subsection(text: str) -> str | None:
    lowered = text.lower()
    for hint in SUBSECTION_HINTS:
        if hint in lowered:
            return hint.replace(" ", "_")
    return None


def _flatten_table(table: list[list[Any]]) -> str:
    rows: list[str] = []
    for row in table or []:
        vals = [str(cell).strip() for cell in row if cell is not None and str(cell).strip()]
        if vals:
            rows.append(" | ".join(vals))
    return _normalize("\n".join(rows))


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_pages_jsonl(path: Path) -> list[dict[str, Any]]:
    pages: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                pages.append(json.loads(line))
    return pages


def _entity_map_by_page(entities_doc: dict[str, Any]) -> dict[int, set[str]]:
    # Convert Phase 2 entities into quick lookup tags for chunk metadata.
    page_tags: dict[int, set[str]] = {}
    entities = entities_doc.get("entities", {})
    for entity_type, records in entities.items():
        for record in records:
            page = int(record.get("page_number", 0))
            if page <= 0:
                continue
            if page not in page_tags:
                page_tags[page] = set()
            page_tags[page].add(entity_type)
    return page_tags


def _build_chunk_id(doc_id: str, page_start: int, page_end: int, idx: int) -> str:
    return f"{doc_id}_p{page_start:03d}_{page_end:03d}_c{idx:04d}"


def _chunk_confidence(content_type: str, tags: list[str]) -> float:
    base = 0.92 if content_type == "table" else 0.82
    if tags:
        base += 0.06
    return min(round(base, 2), 0.98)


def build_chunks(
    pages: list[dict[str, Any]],
    entity_page_tags: dict[int, set[str]],
    doc_id: str,
    max_chars: int,
    overlap_chars: int,
) -> list[ChunkRecord]:
    # Hybrid strategy:
    # 1) sentence-assembled text chunks with overlap
    # 2) table-preserving chunks as separate records
    chunks: list[ChunkRecord] = []
    current_section = "general"
    chunk_index = 1

    for page in pages:
        page_number = int(page.get("page_number", 0))
        text = str(page.get("text", ""))
        lines = [line.strip() for line in text.splitlines() if not _is_noise_line(line)]
        cleaned_text = _normalize("\n".join(lines))
        if cleaned_text:
            current_section = _guess_section(cleaned_text, current_section)

            sentences = _split_sentences(cleaned_text)
            buffer = ""
            for sentence in sentences:
                candidate = f"{buffer} {sentence}".strip() if buffer else sentence
                if len(candidate) <= max_chars:
                    buffer = candidate
                    continue

                if buffer:
                    if _is_low_value_content(buffer):
                        tail = buffer[-overlap_chars:] if overlap_chars > 0 else ""
                        buffer = f"{tail} {sentence}".strip() if tail else sentence
                        continue
                    subsection = _guess_subsection(buffer)
                    source_hash = hashlib.sha256(buffer.encode("utf-8")).hexdigest()[:16]
                    tags = sorted(entity_page_tags.get(page_number, set()))
                    chunk = ChunkRecord(
                        chunk_id=_build_chunk_id(doc_id, page_number, page_number, chunk_index),
                        doc_id=doc_id,
                        content=buffer,
                        content_type="text",
                        section=current_section,
                        subsection=subsection,
                        page_start=page_number,
                        page_end=page_number,
                        citation_anchor=f"page:{page_number}",
                        has_tables=bool(page.get("tables")),
                        table_count=len(page.get("tables", [])),
                        chunk_length_chars=len(buffer),
                        source_hash=source_hash,
                        entity_tags=tags,
                        confidence=_chunk_confidence("text", tags),
                    )
                    chunks.append(chunk)
                    chunk_index += 1

                    tail = buffer[-overlap_chars:] if overlap_chars > 0 else ""
                    buffer = f"{tail} {sentence}".strip()
                else:
                    buffer = sentence

            if buffer:
                if _is_low_value_content(buffer):
                    buffer = ""
                if not buffer:
                    continue
                subsection = _guess_subsection(buffer)
                source_hash = hashlib.sha256(buffer.encode("utf-8")).hexdigest()[:16]
                tags = sorted(entity_page_tags.get(page_number, set()))
                chunk = ChunkRecord(
                    chunk_id=_build_chunk_id(doc_id, page_number, page_number, chunk_index),
                    doc_id=doc_id,
                    content=buffer,
                    content_type="text",
                    section=current_section,
                    subsection=subsection,
                    page_start=page_number,
                    page_end=page_number,
                    citation_anchor=f"page:{page_number}",
                    has_tables=bool(page.get("tables")),
                    table_count=len(page.get("tables", [])),
                    chunk_length_chars=len(buffer),
                    source_hash=source_hash,
                    entity_tags=tags,
                    confidence=_chunk_confidence("text", tags),
                )
                chunks.append(chunk)
                chunk_index += 1

        for table in page.get("tables", []):
            # Tables are stored intact to avoid losing row/column semantics.
            table_text = _flatten_table(table)
            if not table_text or _is_low_value_content(table_text):
                continue
            source_hash = hashlib.sha256(table_text.encode("utf-8")).hexdigest()[:16]
            tags = sorted(entity_page_tags.get(page_number, set()))
            table_chunk = ChunkRecord(
                chunk_id=_build_chunk_id(doc_id, page_number, page_number, chunk_index),
                doc_id=doc_id,
                content=table_text,
                content_type="table",
                section=current_section,
                subsection="table",
                page_start=page_number,
                page_end=page_number,
                citation_anchor=f"page:{page_number}:table",
                has_tables=True,
                table_count=1,
                chunk_length_chars=len(table_text),
                source_hash=source_hash,
                entity_tags=tags,
                confidence=_chunk_confidence("table", tags),
            )
            chunks.append(table_chunk)
            chunk_index += 1

    return chunks


def write_phase3_artifacts(
    chunks: list[ChunkRecord],
    output_dir: Path,
    source_pages_file: Path,
    source_entities_file: Path,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    chunks_path = output_dir / "chunks.jsonl"
    summary_path = output_dir / "chunk_report.json"

    with chunks_path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk.__dict__, ensure_ascii=False) + "\n")

    section_counts: dict[str, int] = {}
    content_type_counts: dict[str, int] = {}
    for chunk in chunks:
        section_counts[chunk.section] = section_counts.get(chunk.section, 0) + 1
        content_type_counts[chunk.content_type] = content_type_counts.get(chunk.content_type, 0) + 1

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_pages_file": str(source_pages_file),
        "source_entities_file": str(source_entities_file),
        "total_chunks": len(chunks),
        "text_chunks": content_type_counts.get("text", 0),
        "table_chunks": content_type_counts.get("table", 0),
        "sections": section_counts,
        "avg_chunk_chars": round(sum(c.chunk_length_chars for c in chunks) / max(len(chunks), 1), 2),
    }

    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    return chunks_path, summary_path


def run_phase3(
    phase1_pages_file: Path,
    phase2_entities_file: Path,
    out_dir: Path,
    doc_id: str,
    max_chars: int,
    overlap_chars: int,
) -> tuple[Path, Path]:
    pages = _load_pages_jsonl(phase1_pages_file)
    entities = _load_json(phase2_entities_file)
    page_tags = _entity_map_by_page(entities)

    chunks = build_chunks(
        pages=pages,
        entity_page_tags=page_tags,
        doc_id=doc_id,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )

    return write_phase3_artifacts(
        chunks=chunks,
        output_dir=out_dir,
        source_pages_file=phase1_pages_file,
        source_entities_file=phase2_entities_file,
    )


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 3 chunking and metadata generation")
    parser.add_argument("--phase1-pages", default="outputs/phase1/pages.jsonl", help="Phase 1 pages jsonl path")
    parser.add_argument(
        "--phase2-entities",
        default="outputs/phase2/structured_entities.json",
        help="Phase 2 entities json path",
    )
    parser.add_argument("--out-dir", default="outputs/phase3", help="Phase 3 output directory")
    parser.add_argument("--doc-id", default="xyz_handbook_v1", help="Document id for chunk ids")
    parser.add_argument("--max-chars", type=int, default=1800, help="Max chars per text chunk")
    parser.add_argument("--overlap-chars", type=int, default=250, help="Overlap chars between adjacent chunks")
    return parser


def main() -> None:
    parser = _build_cli()
    args = parser.parse_args()

    chunks_path, summary_path = run_phase3(
        phase1_pages_file=Path(args.phase1_pages),
        phase2_entities_file=Path(args.phase2_entities),
        out_dir=Path(args.out_dir),
        doc_id=args.doc_id,
        max_chars=args.max_chars,
        overlap_chars=args.overlap_chars,
    )

    report = _load_json(summary_path)
    print("Phase 3 chunking complete")
    print(f"- Chunks file: {chunks_path}")
    print(f"- Report file: {summary_path}")
    print(f"- Total chunks: {report['total_chunks']}")
    print(f"- Text chunks: {report['text_chunks']}")
    print(f"- Table chunks: {report['table_chunks']}")


if __name__ == "__main__":
    main()
