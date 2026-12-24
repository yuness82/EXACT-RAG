# EXACT-RAG Core Algorithm Specification

## 1. Problem Formulation

Given a user query $q$ (with extracted case facts $F_q$) and a document corpus $\mathcal{D}$, conventional RAG seeks a subset $E \subset \mathcal{D}$ maximizing semantic relevance $\text{rel}(q, E)$ to generate an answer $a$.

EXACT-RAG models answer validity through **defeasible reasoning**. A candidate rule $r \in \mathcal{R}$ supports a conclusion $c$ only *prima facie*. The conclusion remains valid if and only if no active **defeater** (exception, restricting condition, temporal invalidity, superseding rule, scope mismatch, or contradictory evidence) invalidates $r$ under $F_q$.

## 2. Defeasibility Obligations

A **Defeasibility Obligation** $O_i$ is a structured verification task attached to a target rule $r$:

$$O_i = \langle \text{id}, r, \tau, \text{intent}, \rho_i, \text{status}, E_i, H_i \rangle$$

Where:
- $\tau \in \{\text{EXCEPTION\_EXISTS}, \text{APPLICABILITY\_RESTRICTED}, \text{TEMPORAL\_INVALIDITY}, \text{SUPERSEDED\_RULE}, \text{CONTRADICTORY\_EVIDENCE}, \text{MISSING\_PREREQUISITE}, \text{SCOPE\_MISMATCH}, \text{AUTHORITY\_CONFLICT}\}$
- $\rho_i \in [0, 1]$ is the estimated **Risk** of leaving $O_i$ unresolved.
- $\text{status} \in \{\text{UNRESOLVED}, \text{SEARCHING}, \text{SUPPORTED}, \text{DEFEATED}, \text{INCONCLUSIVE}, \text{NOT\_APPLICABLE}\}$
- $E_i$ is the set of linked evidence IDs.
- $H_i$ is the append-only state transition history.

## 3. Risk-Aware Obligation Prioritization

At each controller iteration $t$, unresolved obligations are ranked by:

$$\text{Priority}(O_i) = \frac{\text{Risk}(O_i) \times \text{ExpectedInformationGain}(O_i)}{\text{RetrievalCost}(O_i)}$$

- **$\text{Risk}(O_i)$**: Heuristic impact score based on obligation type $\tau$ (e.g., `EXCEPTION_EXISTS` and `SUPERSEDED_RULE` carry high baseline risk) and rule centrality.
- **$\text{ExpectedInformationGain}(O_i)$**: Heuristic estimate of how much resolving $O_i$ reduces conclusion uncertainty (penalizes obligations with repeated similar failed searches).
- **$\text{RetrievalCost}(O_i)$**: Estimated retrieval + inference cost (e.g., deterministic applicability checks have lower cost than multi-query corpus hunts).

> **Note on Calibration**: The initial scoring function uses normalized heuristic estimates in $[0, 1]$ (with cost $\ge 0.1$ to prevent division by zero). These are **not** claimed to be calibrated probabilities. All component values are logged per step to support future learned scoring models.

## 4. Controller Execution Loop

1. **Query & Case Analysis**: Extract entities, conditions $F_q$, temporal constraints, and missing information $M_q$.
2. **Initial Rule Retrieval**: Hybrid search (dense + sparse + rerank) returns bounded candidate rules $\mathcal{R}_0$.
3. **Defeater Discovery**: Generate bounded obligations $\mathcal{O}$ for $\mathcal{R}_0$ using the obligation taxonomy and confidence thresholds.
4. **Loop** while $\neg \text{Stop}(\mathcal{O}, B_t)$:
   a. Rank all `UNRESOLVED` obligations by $\text{Priority}(O_i)$.
   b. Pop highest-priority obligation $O^*$; transition $O^* \to \text{SEARCHING}$.
   c. Dispatch specialized agent(s) based on $\tau(O^*)$:
      - `EXCEPTION_EXISTS` / `APPLICABILITY_RESTRICTED` $\to$ **Exception Hunter**
      - `MISSING_PREREQUISITE` / `SCOPE_MISMATCH` / `TEMPORAL_INVALIDITY` $\to$ **Applicability Verifier**
      - `CONTRADICTORY_EVIDENCE` $\to$ **Counterexample Agent**
      - `SUPERSEDED_RULE` / `AUTHORITY_CONFLICT` $\to$ **Precedence Resolver**
   d. Deduplicate search queries against `executed_queries` to prevent loops.
   e. Store retrieved passages in Evidence Repository with span provenance.
   f. Update $O^*$ status (`SUPPORTED`, `DEFEATED`, `INCONCLUSIVE`, or `NOT_APPLICABLE`) with reason and evidence IDs.
   g. Update remaining budget $B_t$ (iterations, tokens, retrieval calls, wall-clock seconds).
5. **Grounded Answer Generation**: Synthesize final answer strictly from verified evidence, mapping the final state to one of:
   - `SUPPORTED`
   - `SUPPORTED_WITH_CONDITIONS`
   - `DEFEATED`
   - `INSUFFICIENT_EVIDENCE`
   - `CONFLICTING_EVIDENCE`

## 5. Stopping Policy

The controller halts when **any** of the following holds:
1. **All Critical Obligations Resolved**: No `UNRESOLVED` obligation has $\text{Risk}(O_i) \ge \theta_{\text{critical}}$.
2. **Remaining Risk Below Threshold**: Total unresolved risk $\sum_{O \in \text{UNRESOLVED}} \text{Risk}(O) < \theta_{\text{risk}}$.
3. **No New Useful Evidence**: Consecutive iterations yield zero new non-duplicate evidence items.
4. **Irreconcilable Conflict**: Precedence Resolver marks a core conflict as `INCONCLUSIVE` / unresolvable.
5. **Budget Exhausted**: `iterations >= max_iterations`, `retrieval_calls >= max_retrieval_calls`, `tokens_used >= max_tokens`, or `elapsed_seconds >= timeout_seconds`.

When halted by (5) while critical obligations remain `UNRESOLVED`, the Answer Generator **must** surface explicit uncertainty and must not present the answer as fully verified.
