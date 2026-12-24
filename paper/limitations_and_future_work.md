# Limitations and Future Work

## 1. Current Implementation Limitations
- **Offline Mock Inference in Benchmark**: The reported benchmark executed with `llm_provider="mock"` and `embedding_provider="local_tfidf"` rather than live neural LLMs and `BAAI/bge-m3`.
- **Small Evaluation Sample ($n=10$)**: Paired statistical tests (`p = 0.104` t-test, `p = 0.219` Wilcoxon) are underpowered on 10 cases.
- **Heuristic Rule Extraction**: Deterministic regex/pattern rule extraction can miss implicit exceptions or complex nested clauses when `llm_provider="mock"`.
- **Budget vs. Resolution Trade-Off**: Under `max_iterations=6`, `60%` of generated obligations remained `UNRESOLVED`, causing conservative `INSUFFICIENT_EVIDENCE` outputs on some answerable cases.

## 2. Underlying Research Limitations
- **Corpus Completeness**: Failing to retrieve an exception does not prove no exception exists if the corpus itself is incomplete.
- **Missing Provenance**: Conflicting documents without explicit effective dates, authority hierarchy, or repeal clauses cannot be automatically resolved.

## 3. Future Work
1. Evaluate with live `Ollama` / `vLLM` models and `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3`.
2. Expand the bilingual benchmark to 100+ human-annotated legal/compliance cases with inter-annotator agreement.
3. Train a learned `PriorityStrategy` on logged `(Risk, EIG, Cost, Outcome)` trajectories.
