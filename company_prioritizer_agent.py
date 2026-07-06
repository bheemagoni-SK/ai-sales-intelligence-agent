from __future__ import annotations

"""Agno Prioritization agent with deterministic scoring for Top 10 selection."""

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agno.agent import Agent
from agno.models.openai import OpenAIChat


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


@dataclass
class PrioritizationConfig:
    openai_model: str = "gpt-4o-mini"
    min_citations: int = 2
    min_confidence: float = 0.74


class CompanyPrioritizationOrchestrator:
    def __init__(self, config: PrioritizationConfig) -> None:
        self.config = config
        self._validate_env()
        self.prioritizer_agent = Agent(
            name="Company Prioritization Agent",
            model=OpenAIChat(id=config.openai_model),
            instructions=[
                "You are a B2B consulting prioritization strategist.",
                "Use the supplied scores and evidence only.",
                "Return concise rationale text only.",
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
            raise RuntimeError("OPENAI_API_KEY is required for Prioritization agent execution.")

    def _service_alignment_score(self, profile: dict[str, Any]) -> int:
        text = " ".join(
            [
                _safe_text(profile.get("company_overview")),
                _safe_text(profile.get("business_growth")),
                _safe_text(profile.get("financial_highlights")),
                " ".join(profile.get("business_challenges", [])) if isinstance(profile.get("business_challenges"), list) else "",
            ]
        ).lower()

        score = 8
        if any(term in text for term in ("quality", "warranty", "defect", "recall")):
            score += 10
        if any(term in text for term in ("supply", "inventory", "tier", "sourcing", "logistics")):
            score += 7
        if any(term in text for term in ("dealer", "field service", "network", "service center")):
            score += 5
        return min(score, 30)

    def _urgency_score(self, profile: dict[str, Any]) -> int:
        signal_text = _safe_text(profile.get("financial_highlights")).lower()
        challenges = profile.get("business_challenges", [])
        challenges_count = len(challenges) if isinstance(challenges, list) else 0

        score = 6 + min(challenges_count * 4, 12)
        if any(term in signal_text for term in ("decline", "margin", "pressure", "volatility", "negative")):
            score += 7
        return min(score, 25)

    def _readiness_score(self, profile: dict[str, Any]) -> int:
        products = profile.get("products_services", [])
        locations = profile.get("manufacturing_locations", [])
        score = 6
        if isinstance(products, list):
            score += min(len(products), 5)
        if isinstance(locations, list):
            score += min(len(locations) * 2, 8)
        if _safe_text(profile.get("company_type")).lower() in {"oem", "tier-1 supplier"}:
            score += 3
        return min(score, 20)

    def _evidence_depth_score(self, profile: dict[str, Any]) -> tuple[int, int, float]:
        citations = profile.get("citations", [])
        total = len(citations) if isinstance(citations, list) else 0
        high_conf = 0
        confidences: list[float] = []
        if isinstance(citations, list):
            for item in citations:
                if not isinstance(item, dict):
                    continue
                conf = _to_float(item.get("confidence"), 0.0)
                confidences.append(conf)
                if conf >= self.config.min_confidence:
                    high_conf += 1

        avg_conf = round(sum(confidences) / len(confidences), 3) if confidences else 0.0

        score = min(high_conf * 3, 15)
        if score == 0 and total > 0:
            score = min(total, 5)
        return score, total, avg_conf

    def _solution_match_score(self, profile: dict[str, Any]) -> tuple[int, str]:
        company_type = _safe_text(profile.get("company_type"))
        text = " ".join(profile.get("business_challenges", [])) if isinstance(profile.get("business_challenges"), list) else ""
        text = text.lower()

        if company_type == "OEM":
            solution = "Warranty Analytics + Dealer & Field Service Intelligence"
            base = 8
        elif company_type == "Tier-1 Supplier":
            solution = "Supply-Chain Risk Prediction + Warranty Analytics"
            base = 7
        else:
            solution = "Supply-Chain Risk Prediction"
            base = 6

        if any(term in text for term in ("dealer", "service")) and "Dealer" in solution:
            base += 2
        if any(term in text for term in ("supply", "inventory", "tier")) and "Supply-Chain" in solution:
            base += 2
        return min(base, 10), solution

    def _gate_result(self, total_citations: int, avg_confidence: float) -> bool:
        return total_citations >= self.config.min_citations and avg_confidence >= self.config.min_confidence

    def _generate_explanations(
        self,
        profile: dict[str, Any],
        scorecard: dict[str, Any],
        solution: str,
    ) -> dict[str, str]:
        payload = {
            "company_name": profile.get("company_name"),
            "company_type": profile.get("company_type"),
            "scorecard": scorecard,
            "solution": solution,
            "overview": profile.get("company_overview"),
            "growth": profile.get("business_growth"),
            "challenges": profile.get("business_challenges"),
        }
        prompt = (
            "Return JSON with keys: why_selected, relevant_consulting_solution, "
            "expected_business_value, why_strong_potential_customer."
            f"\n\nPayload:\n{json.dumps(payload, ensure_ascii=False)}"
        )
        run = self.prioritizer_agent.run(prompt)
        text = _safe_text(getattr(run, "content", ""))
        try:
            parsed = json.loads(text)
        except Exception:  # noqa: BLE001
            parsed = {}

        return {
            "why_selected": _safe_text(parsed.get("why_selected")) or "Selected due to scorecard strength and evidence-backed consulting fit.",
            "relevant_consulting_solution": _safe_text(parsed.get("relevant_consulting_solution")) or solution,
            "expected_business_value": _safe_text(parsed.get("expected_business_value")) or "Expected value: improved operational KPIs, risk reduction, and margin resilience.",
            "why_strong_potential_customer": _safe_text(parsed.get("why_strong_potential_customer")) or "Strong potential due to demonstrated business need and consultancy-solution alignment.",
        }

    def prioritize(self, profiles: list[dict[str, Any]], top_n: int = 10) -> dict[str, Any]:
        ranked: list[dict[str, Any]] = []

        for profile in profiles:
            service_alignment = self._service_alignment_score(profile)
            urgency = self._urgency_score(profile)
            readiness = self._readiness_score(profile)
            evidence_depth, total_citations, avg_conf = self._evidence_depth_score(profile)
            solution_match, solution = self._solution_match_score(profile)

            total_score = service_alignment + urgency + readiness + evidence_depth + solution_match
            gate_pass = self._gate_result(total_citations=total_citations, avg_confidence=avg_conf)

            scorecard = {
                "service_alignment_0_to_30": service_alignment,
                "urgency_0_to_25": urgency,
                "execution_readiness_0_to_20": readiness,
                "evidence_depth_0_to_15": evidence_depth,
                "solution_match_0_to_10": solution_match,
                "composite_score_0_to_100": total_score,
                "total_citations": total_citations,
                "avg_citation_confidence": avg_conf,
                "gate_pass": gate_pass,
            }

            explanations = self._generate_explanations(profile=profile, scorecard=scorecard, solution=solution)

            ranked.append(
                {
                    "company_name": profile.get("company_name"),
                    "company_type": profile.get("company_type"),
                    "ticker": profile.get("ticker", ""),
                    "scoring": scorecard,
                    "most_relevant_solution": solution,
                    "why_selected": explanations["why_selected"],
                    "relevant_consulting_solution": explanations["relevant_consulting_solution"],
                    "expected_business_value": explanations["expected_business_value"],
                    "why_strong_potential_customer": explanations["why_strong_potential_customer"],
                    "citations": profile.get("citations", []),
                }
            )

        ranked.sort(
            key=lambda row: (
                bool(row["scoring"].get("gate_pass", False)),
                row["scoring"].get("composite_score_0_to_100", 0),
                row["scoring"].get("service_alignment_0_to_30", 0),
                row["scoring"].get("evidence_depth_0_to_15", 0),
            ),
            reverse=True,
        )

        top = ranked[:top_n]
        for idx, row in enumerate(top, start=1):
            row["rank"] = idx

        return {
            "generated_at": _now_iso(),
            "top_n": top_n,
            "total_candidates": len(ranked),
            "selected": top,
            "gate_summary": {
                "min_citations": self.config.min_citations,
                "min_confidence": self.config.min_confidence,
                "pass_count": sum(1 for r in ranked if r["scoring"].get("gate_pass")),
                "fail_count": sum(1 for r in ranked if not r["scoring"].get("gate_pass")),
            },
        }
