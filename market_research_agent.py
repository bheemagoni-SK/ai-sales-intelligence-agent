from __future__ import annotations

"""Agno multi-agent market research orchestration for Indian automotive industry."""

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agno.agent import Agent
from agno.models.openai import OpenAIChat

from phase4_indexer import metadata_first_query
from phase5_answerer import run_phase5


@dataclass
class AgentRunConfig:
    persist_dir: Path = Path("outputs/phase4/chroma_db")
    handbook_collection: str = "xyz_handbook_chunks"
    market_collection: str = "india_auto_market_chunks"
    phase2_entities_file: Path = Path("outputs/phase2/structured_entities.json")
    top_k: int = 8
    min_confidence: float = 0.74
    openai_model: str = "gpt-4o-mini"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _extract_json_block(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _sanitize_research_payload(payload: dict[str, Any]) -> dict[str, Any]:
    organizations_in = payload.get("organizations", [])
    opportunities_in = payload.get("opportunities", [])

    organizations: list[dict[str, Any]] = []
    for item in organizations_in if isinstance(organizations_in, list) else []:
        if not isinstance(item, dict):
            continue
        name = _safe_text(item.get("name")) or "Unknown Organization"
        category = _safe_text(item.get("category")) or "Unknown"
        priority_score = int(max(0, min(100, round(_to_float(item.get("priority_score_0_to_100"), 0.0)))))
        fit_explanation = _safe_text(item.get("fit_explanation"))

        citations_in = item.get("supporting_citations", [])
        citations: list[dict[str, str]] = []
        if isinstance(citations_in, list):
            for citation in citations_in:
                if isinstance(citation, dict):
                    citations.append(
                        {
                            "chunk_id": _safe_text(citation.get("chunk_id")),
                            "citation_anchor": _safe_text(citation.get("citation_anchor")),
                        }
                    )

        organizations.append(
            {
                "name": name,
                "category": category,
                "priority_score_0_to_100": priority_score,
                "fit_explanation": fit_explanation,
                "supporting_citations": citations,
            }
        )

    opportunities: list[dict[str, Any]] = []
    for item in opportunities_in if isinstance(opportunities_in, list) else []:
        if not isinstance(item, dict):
            continue
        citations_in = item.get("supporting_citations", [])
        citations: list[dict[str, str]] = []
        if isinstance(citations_in, list):
            for citation in citations_in:
                if isinstance(citation, dict):
                    citations.append(
                        {
                            "chunk_id": _safe_text(citation.get("chunk_id")),
                            "citation_anchor": _safe_text(citation.get("citation_anchor")),
                        }
                    )
        opportunities.append(
            {
                "description": _safe_text(item.get("description")),
                "category": _safe_text(item.get("category")) or "General",
                "supporting_citations": citations,
            }
        )

    trend_summary_raw = payload.get("trend_summary", [])
    if isinstance(trend_summary_raw, list):
        trend_summary = [_safe_text(item) for item in trend_summary_raw if _safe_text(item)]
    else:
        one_line = _safe_text(trend_summary_raw)
        trend_summary = [one_line] if one_line else []

    assumptions_raw = payload.get("assumptions", [])
    if isinstance(assumptions_raw, list):
        assumptions = [_safe_text(item) for item in assumptions_raw if _safe_text(item)]
    elif isinstance(assumptions_raw, dict):
        assumptions = [f"{_safe_text(k)}: {_safe_text(v)}" for k, v in assumptions_raw.items() if _safe_text(k) or _safe_text(v)]
    else:
        one_line = _safe_text(assumptions_raw)
        assumptions = [one_line] if one_line else []

    return {
        "organizations": organizations,
        "opportunities": opportunities,
        "trend_summary": trend_summary,
        "assumptions": assumptions,
    }


def _sanitize_validation_payload(payload: dict[str, Any], fallback_organizations: list[dict[str, Any]]) -> dict[str, Any]:
    warnings_raw = payload.get("warnings", [])
    warnings = [_safe_text(item) for item in warnings_raw] if isinstance(warnings_raw, list) else [_safe_text(warnings_raw)]

    review_raw = payload.get("must_review_items", [])
    must_review_items: list[dict[str, str]] = []
    if isinstance(review_raw, list):
        for item in review_raw:
            if isinstance(item, dict):
                review_item = _safe_text(item.get("item"))
                review_reason = _safe_text(item.get("reason"))
                if not review_item and not review_reason:
                    continue
                must_review_items.append(
                    {
                        "item": review_item,
                        "reason": review_reason,
                    }
                )

    organizations_raw = payload.get("validated_organizations", fallback_organizations)
    validated_organizations: list[dict[str, Any]] = []
    if isinstance(organizations_raw, list):
        for item in organizations_raw:
            if isinstance(item, dict):
                validated_organizations.append(
                    {
                        "name": _safe_text(item.get("name")) or "Unknown Organization",
                        "fit_explanation": _safe_text(item.get("fit_explanation")),
                        "supporting_citations": item.get("supporting_citations", []),
                    }
                )

    overall_confidence = _to_float(payload.get("overall_confidence"), 0.5)
    overall_confidence = max(0.0, min(1.0, overall_confidence))

    return {
        "overall_confidence": round(overall_confidence, 2),
        "warnings": [w for w in warnings if w],
        "validated_organizations": validated_organizations,
        "must_review_items": must_review_items,
    }


def _apply_confidence_gates(
    validation_payload: dict[str, Any],
    research_payload: dict[str, Any],
    retrieval: dict[str, Any],
    min_citations: int = 2,
    min_confidence: float = 0.78,
) -> dict[str, Any]:
    confidence_by_chunk: dict[str, float] = {}
    for hit in retrieval.get("hits", []):
        chunk_id = _safe_text(hit.get("chunk_id"))
        if not chunk_id:
            continue
        confidence_by_chunk[chunk_id] = _to_float(hit.get("confidence"), 0.0)

    gate_results: list[dict[str, Any]] = []
    gating_failures = 0

    organizations = research_payload.get("organizations", [])
    for org in organizations if isinstance(organizations, list) else []:
        if not isinstance(org, dict):
            continue
        org_name = _safe_text(org.get("name")) or "Unknown Organization"
        citations = org.get("supporting_citations", [])
        citation_items = citations if isinstance(citations, list) else []

        high_conf_count = 0
        for citation in citation_items:
            if not isinstance(citation, dict):
                continue
            chunk_id = _safe_text(citation.get("chunk_id"))
            if confidence_by_chunk.get(chunk_id, 0.0) >= min_confidence:
                high_conf_count += 1

        passes = len(citation_items) >= min_citations and high_conf_count >= min_citations
        if not passes:
            gating_failures += 1

        gate_results.append(
            {
                "organization": org_name,
                "citation_count": len(citation_items),
                "high_confidence_citation_count": high_conf_count,
                "min_citations_required": min_citations,
                "min_confidence_required": min_confidence,
                "passes_gate": passes,
            }
        )

    warnings = list(validation_payload.get("warnings", []))
    if gating_failures > 0:
        warnings.append(
            f"{gating_failures} organization(s) failed strict citation-confidence gates."
        )

    validation_payload["warnings"] = warnings
    validation_payload["gates"] = {
        "min_citations_per_org": min_citations,
        "min_confidence_per_citation": min_confidence,
        "failed_organizations": gating_failures,
        "results": gate_results,
    }
    return validation_payload


def _group_market_hits(hits: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {
        "OEM": [],
        "Tier-1 Supplier": [],
        "Component Manufacturer": [],
        "Unknown": [],
    }
    for hit in hits:
        text = f"{hit.get('content_preview', '')} {hit.get('citation_anchor', '')}".lower()
        category = "Unknown"
        if "tier-1" in text or "tier 1" in text:
            category = "Tier-1 Supplier"
        elif "component" in text or "auto parts" in text:
            category = "Component Manufacturer"
        elif any(name in text for name in ("motors", "suzuki", "mahindra", "leyland", "bajaj", "tvs")):
            category = "OEM"
        grouped[category].append(hit)
    return grouped


def _compute_simple_signals(hits: list[dict[str, Any]]) -> list[str]:
    combined = " ".join(str(hit.get("content_preview", "")) for hit in hits).lower()
    trends: list[str] = []
    if any(term in combined for term in ("ev", "electric", "battery")):
        trends.append("EV adoption and electrification continues to shape strategy.")
    if any(term in combined for term in ("export", "overseas")):
        trends.append("Export momentum is a recurring growth lever.")
    if any(term in combined for term in ("policy", "fame", "pli", "incentive")):
        trends.append("Policy and incentive shifts are material for planning and investments.")
    if any(term in combined for term in ("margin", "cost", "commodity")):
        trends.append("Margin resilience and cost optimization remain board-level priorities.")
    if not trends:
        trends.append("Mixed market outlook with company-specific execution differences.")
    return trends


def _fit_rubric() -> dict[str, str]:
    return {
        "service_alignment": "Signals where analytics/forecasting, demand planning, quality analytics, or connected operations are relevant.",
        "urgency": "Signals of immediate pressure: margin squeeze, demand volatility, recalls, compliance pressure.",
        "execution_readiness": "Signals of digital maturity and adoption readiness.",
        "commercial_potential": "Potential consulting scope breadth and depth.",
    }


class MarketResearchOrchestrator:
    def __init__(self, config: AgentRunConfig) -> None:
        self.config = config
        self._validate_env()

        model = OpenAIChat(id=config.openai_model)

        self.research_agent = Agent(
            name="Indian Auto Research Agent",
            model=model,
            instructions=[
                "You are a strict market research analyst focused on Indian automotive industry.",
                "Use only provided tool outputs and citations.",
                "Return concise JSON-compatible answers when asked.",
            ],
        )
        self.validation_agent = Agent(
            name="Evidence Validation Agent",
            model=model,
            instructions=[
                "Validate evidence sufficiency, freshness, and confidence.",
                "Do not invent data. Mark low-confidence recommendations explicitly.",
            ],
        )
        self.report_agent = Agent(
            name="Market Report Agent",
            model=model,
            instructions=[
                "Produce a concise markdown report from structured validated input.",
                "Use section headers and include cited source links grouped by findings.",
            ],
        )

    @staticmethod
    def _validate_env() -> None:
        if not os.getenv("OPENAI_API_KEY"):
            env_file = Path(".env")
            if env_file.exists():
                for line in env_file.read_text(encoding="utf-8").splitlines():
                    raw = line.strip()
                    if not raw or raw.startswith("#") or "=" not in raw:
                        continue
                    key, value = raw.split("=", 1)
                    if key.strip() == "OPENAI_API_KEY" and value.strip():
                        os.environ["OPENAI_API_KEY"] = value.strip().strip('"').strip("'")
                        break
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is required for Agno agent execution.")

    def get_consultancy_services(self) -> dict[str, Any]:
        service_query = run_phase5(
            query_text="What services and capabilities are offered?",
            persist_dir=self.config.persist_dir,
            collection_name=self.config.handbook_collection,
            phase2_entities_file=self.config.phase2_entities_file,
            top_k=5,
            min_confidence=0.85,
            strict_mode=True,
            use_openai=False,
            openai_model=self.config.openai_model,
            env_file=Path(".env"),
        )

        pricing_query = run_phase5(
            query_text="What pricing and engagement models are available?",
            persist_dir=self.config.persist_dir,
            collection_name=self.config.handbook_collection,
            phase2_entities_file=self.config.phase2_entities_file,
            top_k=5,
            min_confidence=0.85,
            strict_mode=True,
            use_openai=False,
            openai_model=self.config.openai_model,
            env_file=Path(".env"),
        )

        return {
            "services_response": service_query.get("response", {}),
            "pricing_response": pricing_query.get("response", {}),
        }

    def retrieve_market_evidence(self, topic: str) -> dict[str, Any]:
        retrieval = metadata_first_query(
            persist_dir=self.config.persist_dir,
            collection_name=self.config.market_collection,
            query_text=topic,
            top_k=self.config.top_k,
            min_confidence=self.config.min_confidence,
            strict_mode=False,
        )
        return retrieval

    def _run_research_step(
        self,
        topic: str,
        consultancy_context: dict[str, Any],
        market_retrieval: dict[str, Any],
    ) -> dict[str, Any]:
        grouped = _group_market_hits(market_retrieval.get("hits", []))
        trends = _compute_simple_signals(market_retrieval.get("hits", []))

        input_payload = {
            "topic": topic,
            "consultancy_context": consultancy_context,
            "grouped_market_hits": grouped,
            "computed_trends": trends,
            "rubric": _fit_rubric(),
        }

        prompt = (
            "Create candidate organizations and opportunities from the supplied payload. "
            "Return JSON with keys: organizations, opportunities, trend_summary, assumptions. "
            "Each organization item must include: name, category, priority_score_0_to_100, "
            "fit_explanation, supporting_citations."
            f"\n\nPayload:\n{json.dumps(input_payload, ensure_ascii=False)}"
        )
        result = self.research_agent.run(prompt)
        text = _safe_text(getattr(result, "content", ""))

        parsed = _extract_json_block(text)
        if parsed is not None:
            return _sanitize_research_payload(parsed)

        # Fallback keeps pipeline robust when model does not emit valid JSON.
        return {
            "organizations": [],
            "opportunities": [],
            "trend_summary": trends,
            "assumptions": ["Model output was not valid JSON; fallback payload emitted."],
            "raw_model_output": text,
        }

    def _run_validation_step(self, research_payload: dict[str, Any], retrieval: dict[str, Any]) -> dict[str, Any]:
        prompt = (
            "Validate this research payload for evidence sufficiency and confidence. "
            "Return JSON with: overall_confidence, warnings, validated_organizations, must_review_items."
            f"\n\nResearchPayload:\n{json.dumps(research_payload, ensure_ascii=False)}"
            f"\n\nRetrievalMeta:\n{json.dumps(retrieval, ensure_ascii=False)}"
        )
        result = self.validation_agent.run(prompt)
        text = _safe_text(getattr(result, "content", ""))
        parsed = _extract_json_block(text)
        fallback_payload = {
            "overall_confidence": 0.5,
            "warnings": ["Validation model output could not be parsed as JSON."],
            "validated_organizations": research_payload.get("organizations", []),
            "must_review_items": [],
            "raw_model_output": text,
        }
        if parsed is not None:
            sanitized = _sanitize_validation_payload(parsed, research_payload.get("organizations", []))
        else:
            sanitized = _sanitize_validation_payload(fallback_payload, research_payload.get("organizations", []))

        gated = _apply_confidence_gates(
            validation_payload=sanitized,
            research_payload=research_payload,
            retrieval=retrieval,
            min_citations=2,
            min_confidence=self.config.min_confidence,
        )
        if parsed is None:
            gated["raw_model_output"] = text
        return gated

    def _run_report_step(self, final_json: dict[str, Any]) -> str:
        prompt = (
            "Write a compact market research report in markdown for business stakeholders. "
            "Sections required: Executive Summary, Industry Trends, Target Organizations, "
            "Consultancy Fit Rationale, Source Notes."
            f"\n\nInput JSON:\n{json.dumps(final_json, ensure_ascii=False)}"
        )
        result = self.report_agent.run(prompt)
        return _safe_text(getattr(result, "content", ""))

    def run(self, topic: str) -> tuple[dict[str, Any], str]:
        consultancy_context = self.get_consultancy_services()
        market_retrieval = self.retrieve_market_evidence(topic)

        research_json = self._run_research_step(topic, consultancy_context, market_retrieval)
        validation_json = self._run_validation_step(research_json, market_retrieval)

        final_json = {
            "generated_at": _now_iso(),
            "topic": topic,
            "consultancy_context": consultancy_context,
            "market_retrieval": {
                "query": market_retrieval.get("query"),
                "hit_count": len(market_retrieval.get("hits", [])),
                "hits": market_retrieval.get("hits", []),
            },
            "research": research_json,
            "validation": validation_json,
            "scoring_rubric": _fit_rubric(),
        }
        markdown_report = self._run_report_step(final_json)
        return final_json, markdown_report
