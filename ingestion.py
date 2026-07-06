from __future__ import annotations

"""Phase 1 pipeline: extract page text/tables and produce extraction diagnostics.

This script is the baseline profiler for downstream RAG phases. It does not
chunk or embed content; it only prepares structured, page-level artifacts.
"""

import argparse
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pdfplumber


@dataclass
class PageDiagnostics:
	page_number: int
	char_count: int
	word_count: int
	table_count: int
	text_density: float
	likely_scanned: bool
	extraction_warnings: list[str]


@dataclass
class ExtractionReport:
	pdf_path: str
	total_pages: int
	readable_pages: int
	scanned_pages: int
	table_heavy_pages: list[int]
	section_heading_candidates: list[dict[str, Any]]
	ocr_recommended: bool
	generated_at: str


def _extract_heading_candidates(page_text: str, page_number: int) -> list[dict[str, Any]]:
	# Heuristic heading detector used only for section-candidate discovery.
	candidates: list[dict[str, Any]] = []
	if not page_text:
		return candidates

	heading_patterns = [
		re.compile(r"^\d+(?:\.\d+)*\s+.+$"),
		re.compile(r"^[A-Z][A-Z\s&\-]{3,}$"),
	]

	for raw_line in page_text.splitlines():
		line = raw_line.strip()
		if not line:
			continue
		if len(line) > 120:
			continue

		numbered = bool(heading_patterns[0].match(line))
		all_caps = bool(heading_patterns[1].match(line))
		title_case = line == line.title() and len(line.split()) <= 14

		if numbered or all_caps or title_case:
			candidates.append(
				{
					"page_number": page_number,
					"heading": line,
					"kind": "numbered" if numbered else "all_caps" if all_caps else "title_case",
				}
			)

	return candidates


def _safe_extract_page(page: pdfplumber.page.Page) -> tuple[str, list[list[list[str | None]]], list[str]]:
	# Parse text and tables independently so one failure does not drop the page.
	warnings: list[str] = []

	text = ""
	try:
		text = page.extract_text() or ""
	except Exception as exc:  # noqa: BLE001
		warnings.append(f"text_extraction_error: {exc}")

	tables: list[list[list[str | None]]] = []
	try:
		extracted_tables = page.extract_tables() or []
		tables = [table for table in extracted_tables if table]
	except Exception as exc:  # noqa: BLE001
		warnings.append(f"table_extraction_error: {exc}")

	return text, tables, warnings


def run_phase1_extraction(
	pdf_path: Path,
	out_dir: Path,
	min_chars_threshold: int,
	table_heavy_threshold: int,
	ocr_ratio_threshold: float,
) -> tuple[ExtractionReport, Path, Path]:
	# Validate input early to fail fast with a clear message.
	if not pdf_path.exists():
		raise FileNotFoundError(f"PDF path does not exist: {pdf_path}")

	out_dir.mkdir(parents=True, exist_ok=True)
	report_path = out_dir / "extraction_report.json"
	pages_path = out_dir / "pages.jsonl"

	diagnostics: list[PageDiagnostics] = []
	heading_candidates: list[dict[str, Any]] = []
	table_heavy_pages: list[int] = []

	with pdfplumber.open(pdf_path) as pdf, pages_path.open("w", encoding="utf-8") as pages_file:
		# Total pages is useful for quick console diagnostics.
		total_pages = len(pdf.pages)

		for idx, page in enumerate(pdf.pages, start=1):
			# Page-level quality signals drive OCR recommendation later.
			page_text, tables, warnings = _safe_extract_page(page)
			clean_text = page_text.strip()
			word_count = len(clean_text.split()) if clean_text else 0
			char_count = len(clean_text)
			text_density = round(word_count / max(char_count, 1), 6)

			likely_scanned = char_count < min_chars_threshold
			table_count = len(tables)

			if table_count >= table_heavy_threshold:
				table_heavy_pages.append(idx)

			heading_candidates.extend(_extract_heading_candidates(clean_text, idx))

			page_diag = PageDiagnostics(
				page_number=idx,
				char_count=char_count,
				word_count=word_count,
				table_count=table_count,
				text_density=text_density,
				likely_scanned=likely_scanned,
				extraction_warnings=warnings,
			)
			diagnostics.append(page_diag)

			page_record: dict[str, Any] = {
				"page_number": idx,
				"text": clean_text,
				"tables": tables,
				"diagnostics": asdict(page_diag),
			}
			pages_file.write(json.dumps(page_record, ensure_ascii=False) + "\n")

	# OCR recommendation is based on scanned-page ratio threshold.
	scanned_pages = sum(1 for d in diagnostics if d.likely_scanned)
	readable_pages = len(diagnostics) - scanned_pages
	ocr_recommended = (scanned_pages / max(len(diagnostics), 1)) >= ocr_ratio_threshold

	report = ExtractionReport(
		pdf_path=str(pdf_path),
		total_pages=len(diagnostics),
		readable_pages=readable_pages,
		scanned_pages=scanned_pages,
		table_heavy_pages=table_heavy_pages,
		section_heading_candidates=heading_candidates,
		ocr_recommended=ocr_recommended,
		generated_at=datetime.now(timezone.utc).isoformat(),
	)

	with report_path.open("w", encoding="utf-8") as report_file:
		json.dump(asdict(report), report_file, indent=2, ensure_ascii=False)

	return report, report_path, pages_path


def _build_cli() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="Phase 1 PDF extraction and profiling.")
	parser.add_argument(
		"--pdf-path",
		required=True,
		help="Path to the source PDF file.",
	)
	parser.add_argument(
		"--out-dir",
		default="outputs/phase1",
		help="Directory for Phase 1 artifacts.",
	)
	parser.add_argument(
		"--min-chars-threshold",
		type=int,
		default=120,
		help="Minimum extracted characters to consider a page readable.",
	)
	parser.add_argument(
		"--table-heavy-threshold",
		type=int,
		default=2,
		help="Number of tables on a page to mark it table-heavy.",
	)
	parser.add_argument(
		"--ocr-ratio-threshold",
		type=float,
		default=0.05,
		help="If scanned page ratio meets this threshold, OCR is recommended.",
	)
	return parser


def main() -> None:
	parser = _build_cli()
	args = parser.parse_args()

	pdf_path = Path(args.pdf_path)
	out_dir = Path(args.out_dir)

	report, report_path, pages_path = run_phase1_extraction(
		pdf_path=pdf_path,
		out_dir=out_dir,
		min_chars_threshold=args.min_chars_threshold,
		table_heavy_threshold=args.table_heavy_threshold,
		ocr_ratio_threshold=args.ocr_ratio_threshold,
	)

	print("Phase 1 extraction complete")
	print(f"- PDF: {report.pdf_path}")
	print(f"- Total pages: {report.total_pages}")
	print(f"- Readable pages: {report.readable_pages}")
	print(f"- Scanned pages: {report.scanned_pages}")
	print(f"- OCR recommended: {report.ocr_recommended}")
	print(f"- Table-heavy pages: {report.table_heavy_pages}")
	print(f"- Heading candidates: {len(report.section_heading_candidates)}")
	print(f"- Report: {report_path}")
	print(f"- Page records: {pages_path}")


if __name__ == "__main__":
	main()
