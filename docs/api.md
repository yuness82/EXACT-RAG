# EXACT-RAG REST API Reference

Base URL: `http://localhost:8000` (Interactive OpenAPI docs at `/docs`).

## Endpoints

### Documents
- `POST /api/documents/upload` — Upload a document file (PDF, DOCX, TXT, MD, HTML) with optional metadata (`title`, `doc_type`, `authority`, `organizational_scope`, `effective_from`, `effective_to`, `version`, `language`, `access_scope`).
- `POST /api/documents/ingest` — Trigger or re-run background ingestion, structure-aware chunking, rule extraction, and indexing for a document or raw text payload.
- `GET /api/documents` — List ingested documents with chunk and rule counts.
- `DELETE /api/documents/{document_id}` — Delete a document and its chunks/rules/vectors.

### Query & Defeasibility Trace
- `POST /api/query` — Execute an EXACT-RAG query (supports `language`: `"auto" | "en" | "fa"`, `case_facts`, `max_iterations`, `max_retrieval_calls`, `max_tokens`, `timeout_seconds`, `access_scope`).
- `GET /api/query/{query_id}/trace` — Retrieve full LangGraph node execution trace (inputs, outputs, latency, tokens, errors, retries).
- `GET /api/query/{query_id}/evidence` — Retrieve all evidence items (supporting, exceptions, counterevidence) with exact source spans.
- `GET /api/query/{query_id}/obligations` — Retrieve all defeasibility obligations, priorities, state transitions, and search histories.

### System & Agents
- `GET /api/agents/status` — List all 8 agents, their roles, schemas, and recent execution stats.
- `GET /api/system/health` — Check API, Database, Qdrant, and LLM provider health.

### Evaluation & Benchmarking
- `POST /api/evaluation/datasets` — Register or upload a benchmark dataset.
- `POST /api/evaluation/run` — Execute a benchmark or ablation experiment in the background.
- `GET /api/evaluation/results` — List and retrieve evaluation run results, metrics, and statistical comparisons.
