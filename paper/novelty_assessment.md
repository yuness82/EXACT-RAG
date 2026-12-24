# Novelty Assessment and Comparison with Related Work

## 1. What Is Not Novel (Existing Capabilities)
- Hybrid dense + sparse (BM25) retrieval with Reciprocal Rank Fusion and cross-encoder reranking.
- Stateful multi-agent graph orchestration (LangGraph).
- Post-retrieval self-critique (Self-RAG, Asai et al., ICLR 2024) and low-score query repair (CRAG, Yan et al., 2024).
- Formal defeasible reasoning theory (Pollock, 1987; Prakken & Sartor, 2015).

## 2. Proposed Distinguishing Contribution
EXACT-RAG bridges formal defeasible reasoning and agentic RAG through **Defeasibility-Driven Evidence Acquisition**:
1. **Triggering on High-Confidence Hits**: Unlike Self-RAG, CRAG, and FLARE (which trigger extra retrieval when confidence/relevance is low), EXACT-RAG treats high-confidence rule hits as *prima facie* and proactively generates verification obligations to search for defeaters.
2. **Typed Obligation Queue & Risk-Aware Prioritization**: Formalizes eight defeasibility obligation types and prioritizes them via `Priority(O_i) = (Risk * EIG * decay) / Cost` under explicit token, iteration, retrieval-call, and wall-clock budgets.
3. **Corpus-Grounded Counterevidence & Explicit Precedence**: Unlike Multi-Agent Debate (Du et al., ICML 2024), objections must be backed by retrieved document spans, and unresolvable conflicts surface `CONFLICTING_EVIDENCE` rather than silent LLM guessing.
