# EXACT-RAG System Architecture

## 1. Architectural Overview

EXACT-RAG separates **evidence acquisition**, **defeasibility control**, **domain-specific verification**, and **grounded synthesis** into a stateful LangGraph execution pipeline backed by a persistent Evidence Repository.

```mermaid
flowchart TD
    User["User Query (EN / FA)"] --> QA["1. Query & Case Analyzer"]
    QA --> RR["2. Rule Retrieval Agent"]
    RR --> DD["3. Defeater Discovery Agent"]
    DD --> CTRL["Defeasibility-Obligation Controller"]

    CTRL -->|"Select Highest Priority Obligation"| ROUTER{"Obligation Type & Budget"}
    ROUTER -->|"Exception / Restriction"| EH["4. Exception Hunter Agent"]
    ROUTER -->|"Scope / Condition Check"| AV["5. Applicability Verifier Agent"]
    ROUTER -->|"Counterevidence"| CE["6. Counterexample Agent"]
    ROUTER -->|"Conflict / Amendment"| PR["7. Precedence Resolver Agent"]
    ROUTER -->|"Stopping Condition Met"| GEN["8. Grounded Answer Generator"]

    EH --> ER["Evidence Repository (PostgreSQL + Qdrant)"]
    AV --> ER
    CE --> ER
    PR --> ER

    EH --> CTRL
    AV --> CTRL
    CE --> CTRL
    PR --> CTRL

    ER --> GEN
    GEN -->|"Grounded Answer + Verification Status + Citations"| User
```

## 2. Layer Responsibilities

### 2.1. Ingestion & Extraction Layer (`app/ingestion`, `app/extraction`)
- **Format Parsers**: PDF (`pypdf`), DOCX (`python-docx`), HTML (`beautifulsoup4`), Markdown, and plain TXT.
- **Structure-Aware Chunker**: Splits documents along structural boundaries (headings, articles, sections, paragraphs, tables) while preserving `start_offset`, `end_offset`, `page`, `section`, `article`, and metadata (`effective_from`, `effective_to`, `authority`, `organizational_scope`, `version`).
- **Rule Extractor**: Extracts structured `ExtractedRule` Pydantic objects (conditions, exceptions, scope, temporal bounds, confidence, `human_review_required`), strictly separating explicit statements from inferred attributes.

### 2.2. Hybrid Retrieval Layer (`app/retrieval`)
- **Dense Retriever**: Qdrant vector store with configurable embeddings (`BAAI/bge-m3` default, or lightweight/API embeddings).
- **Sparse Retriever**: BM25 (`rank_bm25`) with bilingual English + Persian normalization and tokenization.
- **Hybrid Fusion**: Reciprocal Rank Fusion (RRF) and weighted score combination with metadata filtering (document type, organizational scope, effective dates, access permissions).
- **Reranker**: Cross-encoder reranking (`BAAI/bge-reranker-v2-m3` default, configurable).

### 2.3. Evidence Repository (`app/evidence`, `app/models`)
- **PostgreSQL (SQLAlchemy)**: Stores documents, chunks, extracted rules, obligations, obligation state transitions, evidence items, query traces, and evaluation runs.
- **Qdrant**: Stores dense vectors and metadata payloads for filtered semantic search.

### 2.4. Multi-Agent & Controller Layer (`app/agents`, `app/controller`, `app/orchestration`)
- **LangGraph StateGraph**: Manages shared `ExactRagState`, conditional routing, retry policies, loop prevention (query deduplication), token/retrieval/wall-clock budgets, and per-node execution tracing.
- **Defeasibility-Obligation Controller**: Maintains the obligation queue, computes priority scores, dispatches targeted verification agents, updates obligation states, and evaluates stopping criteria.

### 2.5. Security & Reliability (`app/core`)
- **Untrusted Data Isolation**: Retrieved document chunks are wrapped as untrusted data blocks with prompt-injection sanitization.
- **Access Control**: Document-level `access_scope` / `tenant_id` filtering enforced at retrieval time.
- **Schema Validation**: All agent outputs are validated via Pydantic v2 models; invalid outputs trigger bounded retries or fallback to `INCONCLUSIVE`.
