from __future__ import annotations

"""Phase 4 pipeline: index chunks in Chroma and run strict metadata-first retrieval."""

import argparse
import json
import os
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils import embedding_functions


@dataclass
class RetrievalHit:
    chunk_id: str
    score: float
    page_start: int
    page_end: int
    section: str
    citation_anchor: str
    content_preview: str
    confidence: float
    entity_tags: list[str]


def _load_chunks(chunks_file: Path) -> list[dict[str, Any]]:
    if not chunks_file.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_file}")

    chunks: list[dict[str, Any]] = []
    with chunks_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                chunks.append(json.loads(line))
    return chunks


def _sanitize_metadata(chunk: dict[str, Any], run_id: str) -> dict[str, Any]:
    # Normalize metadata to simple scalar values accepted by Chroma.
    tags = chunk.get("entity_tags", [])
    joined_tags = ",".join(sorted(tags)) if tags else ""

    return {
        "doc_id": str(chunk.get("doc_id", "")),
        "chunk_id": str(chunk.get("chunk_id", "")),
        "content_type": str(chunk.get("content_type", "text")),
        "section": str(chunk.get("section", "general")),
        "subsection": str(chunk.get("subsection") or ""),
        "page_start": int(chunk.get("page_start", 0)),
        "page_end": int(chunk.get("page_end", 0)),
        "citation_anchor": str(chunk.get("citation_anchor", "")),
        "has_tables": bool(chunk.get("has_tables", False)),
        "table_count": int(chunk.get("table_count", 0)),
        "chunk_length_chars": int(chunk.get("chunk_length_chars", 0)),
        "source_hash": str(chunk.get("source_hash", "")),
        "confidence": float(chunk.get("confidence", 0.0)),
        "entity_tags": joined_tags,
        "run_id": run_id,
    }


def _build_collection(client: chromadb.ClientAPI, collection_name: str) -> chromadb.Collection:
    # Local sentence-transformer keeps retrieval self-contained/offline-friendly.
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

    return client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )


def index_chunks(
    chunks_file: Path,
    persist_dir: Path,
    collection_name: str,
    batch_size: int = 32,
) -> dict[str, Any]:
    # Each indexing run gets a run_id + source hash for traceability.
    persist_dir.mkdir(parents=True, exist_ok=True)
    chunks = _load_chunks(chunks_file)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    source_file_hash = _sha256_file(chunks_file)

    client = chromadb.PersistentClient(path=str(persist_dir))
    collection = _build_collection(client, collection_name)

    ids: list[str] = []
    docs: list[str] = []
    metas: list[dict[str, Any]] = []

    indexed_count = 0
    for chunk in chunks:
        chunk_id = str(chunk.get("chunk_id"))
        content = str(chunk.get("content", "")).strip()
        if not chunk_id or not content:
            continue

        ids.append(chunk_id)
        docs.append(content)
        metas.append(_sanitize_metadata(chunk, run_id=run_id))

        if len(ids) >= batch_size:
            _upsert_batch(collection, ids, docs, metas)
            indexed_count += len(ids)
            ids, docs, metas = [], [], []

    if ids:
        _upsert_batch(collection, ids, docs, metas)
        indexed_count += len(ids)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "collection_name": collection_name,
        "persist_dir": str(persist_dir),
        "source_chunks_file": str(chunks_file),
        "source_file_hash": source_file_hash,
        "indexed_chunks": indexed_count,
        "total_in_collection": collection.count(),
    }
    return report


def _upsert_batch(
    collection: chromadb.Collection,
    ids: list[str],
    docs: list[str],
    metas: list[dict[str, Any]],
) -> None:
    # Delete existing ids before add to keep reruns deterministic.
    existing = collection.get(ids=ids)
    if existing and existing.get("ids"):
        collection.delete(ids=ids)

    collection.add(
        ids=ids,
        documents=docs,
        metadatas=metas,
    )


def _sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(8192)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _parse_entity_filter(query: str) -> tuple[str | None, str | None]:
    # Rule-based intent mapper used by strict mode and evaluator expectations.
    lowered = query.lower()
    if any(term in lowered for term in ("price", "pricing", "cost", "charge", "charges", "fee", "fees", "commercial", "proof of concept", "enterprise deployment", "enterprise deployments")):
        return "pricing", "pricing_and_engagement"
    if any(term in lowered for term in ("service", "offering", "capabilities", "solution")):
        return "services", "service_descriptions"
    if any(term in lowered for term in ("approach", "implementation", "architecture", "technical")):
        return "delivery_approach", "technical_approach"
    if any(term in lowered for term in ("sla", "support", "availability", "response")):
        return "sla_terms", None
    return None, None


def _contains_entity_tag(entity_tags_joined: str, tag: str) -> bool:
    if not entity_tags_joined:
        return False
    parts = [t.strip() for t in entity_tags_joined.split(",") if t.strip()]
    return tag in parts


def metadata_first_query(
    persist_dir: Path,
    collection_name: str,
    query_text: str,
    top_k: int,
    min_confidence: float,
    strict_mode: bool,
) -> dict[str, Any]:
    # Strict mode requires detectable intent; otherwise abstain immediately.
    client = chromadb.PersistentClient(path=str(persist_dir))
    collection = _build_collection(client, collection_name)

    entity_filter, section_hint = _parse_entity_filter(query_text)

    if strict_mode and entity_filter is None and section_hint is None:
        return {
            "query": query_text,
            "strict_mode": strict_mode,
            "entity_filter": entity_filter,
            "section_hint": section_hint,
            "min_confidence": min_confidence,
            "abstain": True,
            "abstain_reason": "Unsupported or ambiguous query intent for strict metadata retrieval.",
            "hits": [],
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

    # Pull a larger pool, then apply strict metadata/confidence filtering in code.
    raw = collection.query(
        query_texts=[query_text],
        n_results=max(top_k * 6, 24),
        include=["documents", "metadatas", "distances"],
    )

    metadatas = raw.get("metadatas", [[]])[0]
    documents = raw.get("documents", [[]])[0]
    distances = raw.get("distances", [[]])[0]

    hits: list[RetrievalHit] = []
    for idx, meta in enumerate(metadatas):
        if not meta:
            continue
        confidence = float(meta.get("confidence", 0.0))
        if confidence < min_confidence:
            continue

        section = str(meta.get("section", ""))
        tags_joined = str(meta.get("entity_tags", ""))

        if entity_filter and not _contains_entity_tag(tags_joined, entity_filter):
            continue
        if section_hint and section != section_hint and strict_mode:
            continue

        distance = float(distances[idx]) if idx < len(distances) and distances[idx] is not None else 1.0
        score = max(0.0, 1.0 - distance)
        doc = documents[idx] if idx < len(documents) else ""

        hits.append(
            RetrievalHit(
                chunk_id=str(meta.get("chunk_id", "")),
                score=round(score, 4),
                page_start=int(meta.get("page_start", 0)),
                page_end=int(meta.get("page_end", 0)),
                section=section,
                citation_anchor=str(meta.get("citation_anchor", "")),
                content_preview=_preview(doc),
                confidence=round(confidence, 2),
                entity_tags=[t.strip() for t in tags_joined.split(",") if t.strip()],
            )
        )

    hits = sorted(hits, key=lambda h: h.score, reverse=True)[:top_k]

    abstain = False
    abstain_reason = ""
    if strict_mode and not hits:
        abstain = True
        abstain_reason = (
            "No chunk satisfied strict metadata filter and confidence threshold for this query intent."
        )

    return {
        "query": query_text,
        "strict_mode": strict_mode,
        "entity_filter": entity_filter,
        "section_hint": section_hint,
        "min_confidence": min_confidence,
        "abstain": abstain,
        "abstain_reason": abstain_reason,
        "hits": [h.__dict__ for h in hits],
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def _preview(text: str, max_len: int = 260) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 3] + "..."


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 4: Chroma indexing and metadata-first retrieval")
    sub = parser.add_subparsers(dest="command", required=True)

    index_cmd = sub.add_parser("index", help="Index phase3 chunks into Chroma")
    index_cmd.add_argument("--chunks-file", default="outputs/phase3/chunks.jsonl")
    index_cmd.add_argument("--persist-dir", default="outputs/phase4/chroma_db")
    index_cmd.add_argument("--collection", default="xyz_handbook_chunks")
    index_cmd.add_argument("--batch-size", type=int, default=32)
    index_cmd.add_argument("--report-file", default="outputs/phase4/index_report.json")

    query_cmd = sub.add_parser("query", help="Run metadata-first retrieval query")
    query_cmd.add_argument("--persist-dir", default="outputs/phase4/chroma_db")
    query_cmd.add_argument("--collection", default="xyz_handbook_chunks")
    query_cmd.add_argument("--text", required=True)
    query_cmd.add_argument("--top-k", type=int, default=5)
    query_cmd.add_argument("--min-confidence", type=float, default=0.85)
    query_cmd.add_argument("--strict-mode", action="store_true")
    query_cmd.add_argument("--out-file", default="outputs/phase4/query_result.json")

    return parser


def main() -> None:
    parser = _build_cli()
    args = parser.parse_args()

    if args.command == "index":
        report = index_chunks(
            chunks_file=Path(args.chunks_file),
            persist_dir=Path(args.persist_dir),
            collection_name=args.collection,
            batch_size=args.batch_size,
        )

        report_file = Path(args.report_file)
        report_file.parent.mkdir(parents=True, exist_ok=True)
        with report_file.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)

        print("Phase 4 indexing complete")
        print(f"- Collection: {report['collection_name']}")
        print(f"- Indexed chunks: {report['indexed_chunks']}")
        print(f"- Persist dir: {report['persist_dir']}")
        print(f"- Report: {report_file}")
        return

    result = metadata_first_query(
        persist_dir=Path(args.persist_dir),
        collection_name=args.collection,
        query_text=args.text,
        top_k=args.top_k,
        min_confidence=args.min_confidence,
        strict_mode=args.strict_mode,
    )

    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)

    print("Phase 4 query complete")
    print(f"- Query: {args.text}")
    print(f"- Strict mode: {args.strict_mode}")
    print(f"- Hits: {len(result['hits'])}")
    print(f"- Abstain: {result['abstain']}")
    if result["abstain"]:
        print(f"- Reason: {result['abstain_reason']}")
    print(f"- Output: {out_file}")


if __name__ == "__main__":
    main()
