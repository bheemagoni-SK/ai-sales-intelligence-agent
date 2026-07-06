from __future__ import annotations

"""Agno Company Research agent for per-company profiling."""

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agno.agent import Agent
from agno.models.openai import OpenAIChat

from market_ingestion import COMPANY_CATALOG
from phase4_indexer import metadata_first_query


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


def _to_float(value: Any, default: float | None = None) -> float | None:
    try:
        out = float(value)
        return out
    except (TypeError, ValueError):
        return default


def _load_json(path: Path) -> Any:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _company_catalog_map() -> dict[str, dict[str, str]]:
    mapped: dict[str, dict[str, str]] = {}
    for row in COMPANY_CATALOG:
        mapped[row["name"].lower()] = row
    return mapped


def _sanitize_profile(payload: dict[str, Any], fallback_company: dict[str, str], citations: list[dict[str, Any]]) -> dict[str, Any]:
    name = _safe_text(payload.get("company_name")) or fallback_company.get("name", "Unknown Company")
    ctype = _safe_text(payload.get("company_type")) or fallback_company.get("company_type", "Unknown")

    products_raw = payload.get("products_services", [])
    products_services = [_safe_text(x) for x in products_raw] if isinstance(products_raw, list) else []

    locations_raw = payload.get("manufacturing_locations", [])
    manufacturing_locations = [_safe_text(x) for x in locations_raw] if isinstance(locations_raw, list) else []

    challenges_raw = payload.get("business_challenges", [])
    business_challenges = [_safe_text(x) for x in challenges_raw] if isinstance(challenges_raw, list) else []

    news_raw = payload.get("recent_news", [])
    recent_news: list[dict[str, str]] = []
    if isinstance(news_raw, list):
        for item in news_raw:
            if isinstance(item, dict):
                title = _safe_text(item.get("title"))
                url = _safe_text(item.get("url"))
                if title or url:
                    recent_news.append({"title": title, "url": url})

    return {
        "company_name": name,
        "company_type": ctype,
        "company_overview": _safe_text(payload.get("company_overview")),
        "products_services": products_services,
        "manufacturing_locations": manufacturing_locations,
        "business_growth": _safe_text(payload.get("business_growth")),
        "financial_highlights": _safe_text(payload.get("financial_highlights")),
        "recent_news": recent_news,
        "business_challenges": business_challenges,
        "ticker": fallback_company.get("ticker", ""),
        "market_cap_bucket": _safe_text(payload.get("market_cap_bucket")) or "unknown",
        "revenue_trend": _safe_text(payload.get("revenue_trend")) or "unknown",
        "citations": citations,
        "profile_confidence": max(0.0, min(1.0, _to_float(payload.get("profile_confidence"), 0.72) or 0.72)),
        "generated_at": _now_iso(),
    }


@dataclass
class CompanyResearchConfig:
    persist_dir: Path = Path("outputs/phase4/chroma_db")
    market_collection: str = "india_auto_market_chunks"
    company_collection: str = "company_profiles_chunks"
    company_signals_file: Path = Path("outputs/phase1_company/company_signals.json")
    openai_model: str = "gpt-4o-mini"
    top_k_market: int = 6
    top_k_company: int = 6


class CompanyResearchOrchestrator:
    def __init__(self, config: CompanyResearchConfig) -> None:
        self.config = config
        self._validate_env()

        self.catalog = _company_catalog_map()
        self.signals = _load_json(config.company_signals_file)
        self.signals_by_company = {
            str(row.get("company_name", "")).lower(): row
            for row in self.signals
            if isinstance(row, dict)
        }

        self.research_agent = Agent(
            name="Company Research Agent",
            model=OpenAIChat(id=config.openai_model),
            instructions=[
                "You are an Indian automotive company profiling analyst.",
                "Return strict JSON only using supplied evidence.",
                "Do not fabricate facts beyond evidence snippets.",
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
            raise RuntimeError("OPENAI_API_KEY is required for Company Research agent execution.")

    def _market_hits(self, company_name: str) -> list[dict[str, Any]]:
        result = metadata_first_query(
            persist_dir=self.config.persist_dir,
            collection_name=self.config.market_collection,
            query_text=f"{company_name} products manufacturing growth financial news challenges",
            top_k=self.config.top_k_market,
            min_confidence=0.72,
            strict_mode=False,
        )
        return result.get("hits", [])

    def _company_hits(self, company_name: str) -> list[dict[str, Any]]:
        result = metadata_first_query(
            persist_dir=self.config.persist_dir,
            collection_name=self.config.company_collection,
            query_text=f"{company_name} company profile financial signal",
            top_k=self.config.top_k_company,
            min_confidence=0.72,
            strict_mode=False,
        )
        return result.get("hits", [])

    def profile_company(self, company_name: str, company_type: str) -> dict[str, Any]:
        fallback = self.catalog.get(company_name.lower(), {"name": company_name, "company_type": company_type, "ticker": ""})
        signal = self.signals_by_company.get(company_name.lower(), {})

        market_hits = self._market_hits(company_name)
        company_hits = self._company_hits(company_name)

        citations: list[dict[str, Any]] = []
        for hit in (market_hits + company_hits):
            citations.append(
                {
                    "chunk_id": _safe_text(hit.get("chunk_id")),
                    "citation_anchor": _safe_text(hit.get("citation_anchor")),
                    "confidence": hit.get("confidence"),
                    "section": _safe_text(hit.get("section")),
                }
            )

        prompt_payload = {
            "company_name": company_name,
            "company_type": company_type,
            "financial_signal": signal,
            "market_hits": market_hits,
            "company_hits": company_hits,
            "required_fields": [
                "company_overview",
                "products_services",
                "manufacturing_locations",
                "business_growth",
                "financial_highlights",
                "recent_news",
                "business_challenges",
            ],
        }

        prompt = (
            "Create a JSON company profile from the payload. "
            "Return keys exactly: company_name, company_type, company_overview, products_services, "
            "manufacturing_locations, business_growth, financial_highlights, recent_news, business_challenges, "
            "market_cap_bucket, revenue_trend, profile_confidence."
            f"\n\nPayload:\n{json.dumps(prompt_payload, ensure_ascii=False)}"
        )

        run = self.research_agent.run(prompt)
        text = _safe_text(getattr(run, "content", ""))
        parsed = _extract_json_block(text)

        if parsed is None:
            parsed = {
                "company_name": company_name,
                "company_type": company_type,
                "company_overview": "Limited profile evidence available.",
                "products_services": [],
                "manufacturing_locations": [],
                "business_growth": "Evidence indicates evolving market participation.",
                "financial_highlights": "Refer linked citations for latest updates.",
                "recent_news": [],
                "business_challenges": ["Insufficient structured evidence in current retrieval window."],
                "profile_confidence": 0.6,
            }

        profile = _sanitize_profile(parsed, fallback, citations)
        profile["raw_model_output"] = text if parsed is None else ""
        return profile

    def run(self, candidates: list[dict[str, str]]) -> list[dict[str, Any]]:
        profiles: list[dict[str, Any]] = []
        seen: set[str] = set()

        for item in candidates:
            name = _safe_text(item.get("name"))
            ctype = _safe_text(item.get("category")) or _safe_text(item.get("company_type")) or "Unknown"
            if not name:
                continue
            key = name.lower()
            if key in seen:
                continue
            seen.add(key)
            profiles.append(self.profile_company(name, ctype))

        return profiles
