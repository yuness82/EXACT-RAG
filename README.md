# EXACT-RAG: Exception-Aware Multi-Agent Retrieval-Augmented Generation Through Defeasibility-Driven Evidence Acquisition

EXACT-RAG is a research-grade, modular Retrieval-Augmented Generation system designed to improve answer reliability in rule-governed, policy, legal, and compliance domains (supporting both English and Persian).

Unlike conventional RAG systems that optimize solely for semantic relevance to a user query, EXACT-RAG implements **Defeasibility-Driven Evidence Acquisition**: after retrieving candidate rules supporting a preliminary conclusion, it generates and resolves **Defeasibility Obligations**—actively hunting for exceptions, restricting conditions, temporal/organizational scope limits, superseding amendments, and counterexamples.

## Key Capabilities

- **Defeasibility-Obligation Controller**: Risk-aware prioritization (`Priority = (Risk * ExpectedInformationGain) / RetrievalCost`), state-machine lifecycle (`UNRESOLVED -> SEARCHING -> SUPPORTED | DEFEATED | INCONCLUSIVE | NOT_APPLICABLE`), and budget-aware dynamic stopping.
- **7 Specialized Agents + Grounded Answer Generator** orchestrated via **LangGraph**:
  1. Query & Case Analyzer
  2. Rule Retrieval Agent
  3. Defeater Discovery Agent
  4. Exception Hunter Agent
  5. Applicability Verifier Agent
  6. Counterexample Agent
  7. Precedence Resolver Agent
  8. Grounded Answer Generator
- **Structure-Aware Ingestion & Rule Extraction**: Supports PDF, DOCX, TXT, Markdown, and HTML with span-level provenance (`page`, `section`, `article`, `paragraph`, `start_offset`, `end_offset`).
- **Hybrid Retrieval**: Dense (Qdrant + BGE-M3 or configurable embeddings) + Sparse (BM25) + Cross-Encoder Reranking (BGE-Reranker or configurable reranker).
- **Bilingual Support**: Full English and Persian (Farsi) text normalization, tokenization, and prompt/response support.
- **Reproducible Research Benchmark**: 8 baselines (Naive, Hybrid, Hybrid+Reranker, Self-RAG-inspired, CRAG-inspired, Standard Multi-Agent, Multi-Agent Debate, EXACT-RAG), 7 ablation configurations, paired statistical testing, and CSV/JSON reporting.

## Quick Start (Local Development)

### 1. Backend Setup

```bash
cd exact-rag/backend
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and configure your LLM provider (Ollama, vLLM, or OpenAI-compatible endpoint).

Run database migrations / initialize DB and start FastAPI:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 2. Frontend Setup

```bash
cd exact-rag/frontend
npm install
npm run dev
```

### 3. Docker Compose Deployment

```bash
cd exact-rag
cp .env.example .env
docker compose up --build
```

Services:
- **Backend API**: `http://localhost:8000` (Docs at `http://localhost:8000/docs`)
- **Frontend UI**: `http://localhost:3000`
- **PostgreSQL**: `localhost:5432`
- **Qdrant**: `localhost:6333`

## Running Tests & Benchmarks

```bash
# Run unit and integration tests
cd exact-rag/backend
pytest -v

# Run reproducible benchmark & ablation suite
cd exact-rag
python -m benchmark.experiments.run_benchmark --config benchmark/experiments/default_config.json
```

## Documentation

- [Architecture Overview](docs/architecture.md)
- [EXACT-RAG Algorithm Specification](docs/algorithm.md)
- [REST API Reference](docs/api.md)
- [Research Methodology & Related Work](docs/research_methodology.md)
