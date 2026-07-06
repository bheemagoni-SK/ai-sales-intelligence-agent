## Market Research Agent (Agno)

This repository now includes a strict-compliance market research workflow for the Indian automotive industry.

### New modules

- `market_ingestion.py`: Collects source metadata/snippets, writes market artifacts, creates chunks, and indexes to Chroma.
- `market_research_agent.py`: Agno multi-agent orchestration (Research, Validation, Report) with consultancy-context retrieval from existing RAG outputs.
- `run_market_research.py`: CLI entrypoint to run ingestion (optional) and produce final report outputs.

### Preconditions

1. Existing consultancy handbook pipeline artifacts should exist:
	- `outputs/phase2/structured_entities.json`
	- `outputs/phase4/chroma_db` with `xyz_handbook_chunks` indexed
2. Set `OPENAI_API_KEY` in the environment for Agno agent execution.

### Commands

Run market ingestion only:

```bash
python market_ingestion.py --topic "Indian automotive industry trends" --per-source-limit 8
```

Run end-to-end market research with data refresh:

```bash
python run_market_research.py --refresh-market-data --topic "Research the Indian automotive industry"
```

Run end-to-end using existing market index (no refresh):

```bash
python run_market_research.py --topic "Identify OEMs, Tier-1 suppliers, and component makers with consulting opportunities"
```

### Output artifacts

- `outputs/phase1_market/market_records.jsonl`
- `outputs/phase1_market/market_signals.json`
- `outputs/phase1_market/fetch_report.json`
- `outputs/phase3_market/chunks.jsonl`
- `outputs/phase3_market/chunk_report.json`
- `outputs/market_research/report.json`
- `outputs/market_research/report.md`
- `outputs/market_research/run_manifest.json`

## Company Research + Prioritization (Stage 2)

This stage adds:

- Company Research Agent: generates per-company profiles.
- Prioritization Agent: ranks candidates and outputs Top 10 best-fit targets.

### New modules

- `company_ingestion.py`: Collects company-level financial/news signals and indexes company profile chunks.
- `company_research_agent.py`: Builds structured profile for each candidate company.
- `company_prioritizer_agent.py`: Scores and ranks companies using evidence-aware gates.
- `run_company_research.py`: Orchestrates stage 2 and writes final artifacts.

### Commands

Run company ingestion only:

```bash
python company_ingestion.py
```

Run stage 2 with refresh:

```bash
python run_company_research.py --refresh-company-data --market-report outputs/market_research/report.json --top-n 10
```

Run stage 2 without refresh:

```bash
python run_company_research.py --market-report outputs/market_research/report.json --top-n 10
```

### Stage 2 artifacts

- `outputs/company_research/company_profiles.jsonl`
- `outputs/company_research/company_profiles.json`
- `outputs/company_research/company_prioritization.json`
- `outputs/company_research/prioritized_top10.md`
- `outputs/company_research/run_manifest.json`

### Compliance behavior

- Uses search metadata/snippets and market API signals.
- Does not bypass paywalls.
- Logs skipped/unsupported source results in fetch reports.
