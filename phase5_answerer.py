from __future__ import annotations

"""Phase 5 pipeline: assemble strict, citation-backed answers.

Default mode is deterministic/template-based; optional OpenAI mode can polish
wording while still grounding on strict retrieval evidence.
"""

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import OpenAI

from phase4_indexer import metadata_first_query


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _dedupe_keep_order(values: list[str]) -> list[str]:
    # Preserve original order while removing repeats from noisy extraction.
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        key = value.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(value.strip())
    return out


def _build_citations(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Keep citation schema compact and stable for downstream consumers/UI.
    citations: list[dict[str, Any]] = []
    for hit in hits:
        citations.append(
            {
                "chunk_id": hit.get("chunk_id"),
                "citation_anchor": hit.get("citation_anchor"),
                "page_start": hit.get("page_start"),
                "page_end": hit.get("page_end"),
                "section": hit.get("section"),
                "score": hit.get("score"),
                "confidence": hit.get("confidence"),
                "content_preview": hit.get("content_preview"),
            }
        )
    return citations


def _clean_sentence(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _extract_pricing_summary(phase2: dict[str, Any]) -> dict[str, Any]:
    # Pull pricing-relevant lines for deterministic narrative construction.
    entities = phase2.get("entities", {})
    pricing_records = entities.get("pricing", [])
    model_records = entities.get("engagement_models", [])

    models = _dedupe_keep_order([str(item.get("value", "")).strip() for item in model_records])

    pricing_text = [str(item.get("value", "")).strip() for item in pricing_records]
    charge_lines: list[str] = []
    for line in pricing_text:
        lower = line.lower()
        if any(k in lower for k in ("custom-quoted", "lakhs", "crores", "lump-sum", "retainer", "daily", "weekly")):
            charge_lines.append(_clean_sentence(line))
    charge_lines = _dedupe_keep_order(charge_lines)

    return {
        "engagement_models": models,
        "charge_notes": charge_lines[:6],
    }


def _extract_services_summary(phase2: dict[str, Any], hits: list[dict[str, Any]]) -> dict[str, Any]:
    entities = phase2.get("entities", {})
    service_records = entities.get("services", [])
    services = _dedupe_keep_order([str(item.get("value", "")).strip() for item in service_records])

    capability_lines: list[str] = []
    for hit in hits:
        preview = str(hit.get("content_preview", ""))
        for sentence in re.split(r"(?<=[.!?])\s+", preview):
            clean = _clean_sentence(sentence)
            lower = clean.lower()
            if any(k in lower for k in ("key capabilities", "what we do", "dashboard", "predict", "forecast", "alerts")):
                capability_lines.append(clean)
    capability_lines = _dedupe_keep_order(capability_lines)

    return {
        "services": services,
        "capability_notes": capability_lines[:5],
    }


def _extract_delivery_summary(hits: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for hit in hits:
        preview = str(hit.get("content_preview", ""))
        for sentence in re.split(r"(?<=[.!?])\s+", preview):
            clean = _clean_sentence(sentence)
            lower = clean.lower()
            if any(k in lower for k in ("data ingestion", "pipeline", "machine learning", "security", "dashboard", "alerts")):
                lines.append(clean)
    return _dedupe_keep_order(lines)[:6]


def _compose_answer(
    query_result: dict[str, Any],
    phase2: dict[str, Any],
) -> dict[str, Any]:
    # Compose by intent so strict mode behavior stays deterministic and testable.
    hits = query_result.get("hits", [])
    entity_filter = query_result.get("entity_filter")

    if query_result.get("abstain", False):
        return {
            "status": "abstain",
            "answer": "I cannot provide a reliable answer under strict mode for this query.",
            "reason": query_result.get("abstain_reason", "No qualifying evidence."),
            "citations": [],
            "structured_answer": {},
        }

    citations = _build_citations(hits)

    if entity_filter == "pricing":
        summary = _extract_pricing_summary(phase2)
        models = summary.get("engagement_models", [])
        charge_notes = summary.get("charge_notes", [])

        lines: list[str] = []
        if models:
            lines.append("Engagement models offered: " + ", ".join(models) + ".")
        if charge_notes:
            lines.append("Charges are described as follows: " + " ".join(charge_notes[:3]))
        lines.append("Final commercials are confirmed after discovery/scoping, so exact fixed price cards are not listed in the handbook.")

        return {
            "status": "answered",
            "answer": " ".join(lines),
            "reason": "Answered from pricing-tagged chunks under strict metadata filtering.",
            "citations": citations,
            "structured_answer": {
                "engagement_models": models,
                "charge_notes": charge_notes,
            },
        }

    if entity_filter == "services":
        summary = _extract_services_summary(phase2, hits)
        services = summary.get("services", [])
        capability_notes = summary.get("capability_notes", [])

        lines = []
        if services:
            lines.append("Services provided: " + ", ".join(services) + ".")
        if capability_notes:
            lines.append("Capabilities include: " + " ".join(capability_notes[:3]))

        return {
            "status": "answered",
            "answer": " ".join(lines),
            "reason": "Answered from service-tagged chunks under strict metadata filtering.",
            "citations": citations,
            "structured_answer": {
                "services": services,
                "capability_notes": capability_notes,
            },
        }

    if entity_filter == "delivery_approach":
        approach_notes = _extract_delivery_summary(hits)
        answer = "Technical approach highlights: " + " ".join(approach_notes) if approach_notes else "No clear delivery approach lines were found."
        return {
            "status": "answered" if approach_notes else "abstain",
            "answer": answer,
            "reason": "Answered from delivery-approach-tagged chunks." if approach_notes else "Insufficient approach evidence.",
            "citations": citations if approach_notes else [],
            "structured_answer": {"approach_notes": approach_notes},
        }

    if entity_filter == "sla_terms":
        sla_lines = []
        for hit in hits:
            preview = str(hit.get("content_preview", ""))
            for sentence in re.split(r"(?<=[.!?])\s+", preview):
                clean = _clean_sentence(sentence)
                lower = clean.lower()
                if any(k in lower for k in ("sla", "support", "monitoring", "response", "alerts")):
                    sla_lines.append(clean)
        sla_lines = _dedupe_keep_order(sla_lines)

        if not sla_lines:
            return {
                "status": "abstain",
                "answer": "I cannot provide a reliable SLA answer from available strict evidence.",
                "reason": "SLA intent matched, but no sufficiently explicit SLA lines were found.",
                "citations": [],
                "structured_answer": {},
            }

        return {
            "status": "answered",
            "answer": "SLA/support related points: " + " ".join(sla_lines[:4]),
            "reason": "Answered from SLA-tagged chunks.",
            "citations": citations,
            "structured_answer": {"sla_notes": sla_lines},
        }

    return {
        "status": "abstain",
        "answer": "I cannot answer this query under strict policy.",
        "reason": "Unsupported query intent for deterministic Phase 5 templates.",
        "citations": [],
        "structured_answer": {},
    }


def _load_api_key_from_env_file(env_path: Path) -> str | None:
    # Lightweight .env parser to avoid introducing additional dependencies.
    if not env_path.exists():
        return None

    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        if key.strip() == "OPENAI_API_KEY":
            return value.strip().strip('"').strip("'")
    return None


def _synthesize_with_openai(
    query_text: str,
    deterministic_response: dict[str, Any],
    retrieval: dict[str, Any],
    model: str,
    env_file: Path,
) -> dict[str, Any]:
    # OpenAI synthesis is optional and never overrides strict abstain decisions.
    if deterministic_response.get("status") == "abstain":
        return {
            "status": "skipped",
            "answer": "",
            "reason": "Skipped OpenAI generation because strict-mode response abstained.",
            "model": model,
        }

    api_key = os.getenv("OPENAI_API_KEY") or _load_api_key_from_env_file(env_file)
    if not api_key:
        return {
            "status": "unavailable",
            "answer": "",
            "reason": "OPENAI_API_KEY was not found in environment or .env file.",
            "model": model,
        }

    client = OpenAI(api_key=api_key)

    citations = deterministic_response.get("citations", [])
    citation_lines = []
    for item in citations:
        anchor = item.get("citation_anchor", "")
        preview = item.get("content_preview", "")
        citation_lines.append(f"- {anchor}: {preview}")

    prompt = (
        # Prompt explicitly limits generation to retrieved evidence.
        "You are generating a strict, citation-grounded answer for a consulting handbook retrieval system. "
        "Use only the provided evidence snippets and do not invent details. "
        "If evidence does not provide exact numeric prices, explicitly state that pricing is custom-quoted. "
        "Return plain text, 4-8 sentences max, and include citation anchors inline like (page:16).\n\n"
        f"User query: {query_text}\n\n"
        f"Deterministic draft answer:\n{deterministic_response.get('answer', '')}\n\n"
        "Evidence snippets:\n"
        + "\n".join(citation_lines)
    )

    try:
        completion = client.responses.create(
            model=model,
            input=prompt,
            temperature=0,
        )
        text = completion.output_text.strip()
        return {
            "status": "answered",
            "answer": text,
            "reason": "Generated by OpenAI from strict retrieval evidence.",
            "model": model,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "error",
            "answer": "",
            "reason": f"OpenAI generation failed: {type(exc).__name__}",
            "model": model,
        }


def run_phase5(
    query_text: str,
    persist_dir: Path,
    collection_name: str,
    phase2_entities_file: Path,
    top_k: int,
    min_confidence: float,
    strict_mode: bool,
    use_openai: bool,
    openai_model: str,
    env_file: Path,
) -> dict[str, Any]:
    # Retrieval always runs first; answer generation is downstream of that result.
    query_result = metadata_first_query(
        persist_dir=persist_dir,
        collection_name=collection_name,
        query_text=query_text,
        top_k=top_k,
        min_confidence=min_confidence,
        strict_mode=strict_mode,
    )

    phase2 = _load_json(phase2_entities_file)
    answer_payload = _compose_answer(query_result, phase2)

    openai_payload: dict[str, Any] | None = None
    if use_openai:
        openai_payload = _synthesize_with_openai(
            query_text=query_text,
            deterministic_response=answer_payload,
            retrieval=query_result,
            model=openai_model,
            env_file=env_file,
        )

    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "query": query_text,
        "strict_mode": strict_mode,
        "retrieval": query_result,
        "response": answer_payload,
    }
    if openai_payload is not None:
        result["openai_response"] = openai_payload
    return result


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 5 deterministic answer assembly")
    parser.add_argument("--text", required=True, help="User question")
    parser.add_argument("--persist-dir", default="outputs/phase4/chroma_db")
    parser.add_argument("--collection", default="xyz_handbook_chunks")
    parser.add_argument("--phase2-entities", default="outputs/phase2/structured_entities.json")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-confidence", type=float, default=0.85)
    parser.add_argument("--strict-mode", action="store_true")
    parser.add_argument("--use-openai", action="store_true", help="Generate an optional OpenAI-polished answer from strict evidence")
    parser.add_argument("--openai-model", default="gpt-4o-mini", help="OpenAI model id for optional synthesis")
    parser.add_argument("--env-file", default=".env", help="Path to .env file containing OPENAI_API_KEY")
    parser.add_argument("--out-file", default="outputs/phase5/answer.json")
    return parser


def main() -> None:
    args = _build_cli().parse_args()

    result = run_phase5(
        query_text=args.text,
        persist_dir=Path(args.persist_dir),
        collection_name=args.collection,
        phase2_entities_file=Path(args.phase2_entities),
        top_k=args.top_k,
        min_confidence=args.min_confidence,
        strict_mode=args.strict_mode,
        use_openai=args.use_openai,
        openai_model=args.openai_model,
        env_file=Path(args.env_file),
    )

    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)

    response = result["response"]
    print("Phase 5 answer assembly complete")
    print(f"- Query: {result['query']}")
    print(f"- Status: {response['status']}")
    print(f"- Strict mode: {result['strict_mode']}")
    print(f"- Citations: {len(response.get('citations', []))}")
    if "openai_response" in result:
        print(f"- OpenAI status: {result['openai_response'].get('status')}")
        print(f"- OpenAI model: {result['openai_response'].get('model')}")
    print(f"- Output: {out_file}")


if __name__ == "__main__":
    main()
