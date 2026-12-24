# Research Methodology, Related Work, and Gap Analysis

## 1. Research Objective & Falsifiable Hypothesis

**Central Research Question**:
> *Does explicitly generating, prioritizing, and resolving defeasibility obligations lead to better evidence coverage, exception detection, applicability decisions, and answer reliability under a comparable retrieval and inference budget?*

EXACT-RAG is designed so this hypothesis can be tested and potentially falsified against strong baselines under controlled token and retrieval budgets.

## 2. Related Work Review

1. **Standard & Hybrid RAG (Lewis et al., 2020; Dense + BM25 + Cross-Encoder Reranking)**
   - *Mechanism*: Retrieves top-$k$ passages by semantic/lexical similarity and conditions generation on them.
   - *Limitation*: Optimizes topical relevance. An exception or amendment phrased with different terminology or located in another section/document often ranks below the main rule and is omitted.

2. **Self-RAG (Asai et al., 2023)**
   - *Mechanism*: Trains/prompts a model to emit reflection tokens (`Retrieve`, `ISREL`, `ISSUP`, `ISUSE`) to critique its own retrieved passages and generation.
   - *Limitation*: Evaluates whether retrieved passages *support* the generated claim, not whether *unretrieved* exceptions or superseding rules *defeat* it.

3. **Corrective RAG / CRAG (Yan et al., 2024)**
   - *Mechanism*: Uses a retrieval evaluator to classify retrieved documents as `Correct`, `Incorrect`, or `Ambiguous`, triggering query rewriting or web search when retrieval quality is low.
   - *Limitation*: Triggers correction only when initial retrieval looks weak. In rule-governed domains, initial retrieval often looks *highly relevant and correct* (e.g., matching the exact eligibility rule) while missing a separate exception clause.

4. **Multi-Agent RAG & Multi-Agent Debate (Du et al., 2023; Liang et al., 2023)**
   - *Mechanism*: Multiple LLM agents propose and critique answers across debate rounds.
   - *Limitation*: Debate without targeted corpus acquisition relies on parametric knowledge or the same initial context, risking sycophancy or hallucinated objections without grounded source spans.

5. **Defeasible Reasoning in AI & Law (Pollock, 1987; Prakken & Sartor, 2015)**
   - *Mechanism*: Formalizes *prima facie* rules, rebutting defeaters, undercutting defeaters, and priority/precedence relations.
   - *Gap*: Classical defeasible logic assumes rules are already formalized in a knowledge base; EXACT-RAG bridges this with unstructured/semi-structured document corpora via obligation-driven retrieval.

## 3. Technical Gap Analysis & Distinguishing Contribution

| Dimension | Hybrid + Rerank | Self-RAG-Inspired | CRAG-Inspired | Multi-Agent Debate | **EXACT-RAG** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Primary Retrieval Objective | Topical similarity | Support verification | Relevance repair | None (debate over context) | **Defeasibility obligation resolution** |
| Action on High-Confidence Initial Hit | Stop & generate | Accept if `ISSUP` | Accept if `Correct` | Critique in-context | **Generate & hunt defeaters (exceptions, amendments, scope)** |
| Counterevidence Grounding | Passive | Passive | External fallback | Often ungrounded | **Mandatory corpus span provenance** |
| Conflict Resolution | Implicit in LLM | Implicit in LLM | Implicit in LLM | Majority / judge | **Explicit Precedence Resolver + Unresolved state** |
| Budget Control | Fixed top-$k$ | Reflection loop | Single-pass repair | Fixed rounds | **Risk-aware priority queue + dynamic stopping** |

> **Honesty on Baselines**: Our benchmark includes *inspired* implementations of Self-RAG and CRAG using the same configurable LLM/retriever stack (rather than fine-tuned reflection token checkpoints from the original papers). Every baseline adapter explicitly documents what is implemented and what published details differ.

## 4. Evaluation Metrics (Operational Definitions)

- **Retrieval Metrics** (Unit: query, Ground Truth: `gold_supporting_evidence ∪ gold_exceptions ∪ gold_counterevidence`):
  - `Recall@K`, `Precision@K`, `MRR`, `nDCG@K`
- **Task-Specific Defeasibility Metrics** (Unit: query):
  - `Exception Recall`: $|E_{\text{retrieved}} \cap E_{\text{gold\_exc}}| / |E_{\text{gold\_exc}}|$ (for queries with gold exceptions).
  - `Exception Precision`: $|E_{\text{retrieved\_exc}} \cap E_{\text{gold\_exc}}| / |E_{\text{retrieved\_exc}}|$.
  - `Applicability Accuracy`: Exact match of predicted applicability / answer status against `expected_answer_status`.
  - `Counterevidence Recall`: $|E_{\text{retrieved}} \cap E_{\text{gold\_counter}}| / |E_{\text{gold\_counter}}|$.
  - `Defeasibility Resolution Rate`: Fraction of generated obligations reaching a terminal resolved state (`SUPPORTED`, `DEFEATED`, `NOT_APPLICABLE`) rather than remaining `UNRESOLVED` or `INCONCLUSIVE`.
  - `False Positive Answer Rate`: Fraction of `DEFEATED` or `INSUFFICIENT_EVIDENCE` gold cases where the system outputs `SUPPORTED`.
  - `Unresolved Obligation Rate`: Fraction of obligations still `UNRESOLVED` at termination.
- **Answer Metrics**:
  - `Answer Accuracy` (token/semantic overlap + status alignment), `Faithfulness` (fraction of claims backed by retrieved spans), `Answer Completeness`, `Citation Precision`, `Citation Recall`.
- **Efficiency Metrics**:
  - `Latency (ms)`, `Tokens per query`, `Retrieval calls`, `Agent executions`, `Estimated cost (USD)`.

## 5. Statistical Reliability

Experiments use fixed random seeds (`seed=42` default), report mean and 95% bootstrap confidence intervals, and compute paired Wilcoxon signed-rank / paired t-tests against baselines under matched retrieval/token budgets.
