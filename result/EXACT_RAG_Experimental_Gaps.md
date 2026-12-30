# EXACT-RAG Experimental Gaps & Required Follow-Up Studies

This document catalogs the empirical evidence and experiments **still required** before submitting EXACT-RAG to a top-tier main-track venue (e.g., ACL, EMNLP, SIGIR, NeurIPS). All items below are explicitly acknowledged as missing in `EXACT_RAG_Revised_Paper`.

## 1. Live Neural LLM & Neural Embedding Evaluation (Critical)
- **Current State**: The executed benchmark (`sample_bilingual_v1_results.json`) ran with `llm_provider="mock"`, `embedding_provider="local_tfidf"`, and `reranker_provider="heuristic_overlap"`.
- **Gap**: Mock mode tests architectural control flow, deterministic rule extraction, applicability verification, and retrieval mechanics, **not** neural LLM reasoning quality, prompt-injection robustness under real models, or `BAAI/bge-m3` / `BAAI/bge-reranker-v2-m3` semantic retrieval.
- **Required Experiment**: Execute `run_benchmark.py` with live local inference (`Ollama` e.g. `qwen2.5:7b` / `llama3.1:8b`, or `vLLM`) and `sentence_transformers` (`BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3`), logging actual token counts, API latency, and monetary/compute cost.

## 2. Dataset Scale & Statistical Power (Critical)
- **Current State**: `sample_bilingual_v1` contains $n=10$ curated synthetic cases ($8$ English, $2$ Persian) over $9$ documents.
- **Gap**: Paired tests yield $p = 0.10389$ ($t$-test) and $p = 0.21875$ (Wilcoxon), which do **not** achieve statistical significance ($\alpha = 0.05$).
- **Required Experiment**: Expand the benchmark to $\ge 100$–$300$ real-world or expert-annotated policy/legal/regulatory cases with independent human annotators and inter-annotator agreement ($\kappa$).

## 3. Multi-Seed Nondeterminism & Effect Size Reporting
- **Current State**: Single deterministic seed (`seed=42`) because `mock` mode is deterministic.
- **Gap**: With live stochastic LLMs (`temperature > 0`), multiple runs (e.g., 3–5 seeds) are needed to measure variance, paired Cohen's $d$ / Cliff's $\delta$, and McNemar's test on binary `AppAcc` / `FPR`.

## 4. Hyperparameter & Budget Sensitivity Experiments
- **Current State**: Fixed controller budget ($I_{\max}=6$, $R_{\max}=18$, $\theta_{\text{crit}}=0.65$, $\theta_{\text{risk}}=0.35$) resulted in `0.600` `Unresolved Obligation Rate`.
- **Required Experiments**:
  - Sweep $I_{\max} \in \{4, 6, 8, 12, 16\}$ and $R_{\max} \in \{10, 18, 25, 35\}$ to plot the Pareto frontier of `AppAcc` and `UnresRate` vs. `Latency` and `Tokens`.
  - Sensitivity sweep over `Risk`, `EIG`, and `Cost` weights to explain why FIFO (`0.600` AppAcc, `20.1 ms`) outperformed Risk-Aware (`0.500` AppAcc, `11.9 ms`) on `n=10`.
  - Dynamic Stopping Policy ablation (removing early risk-threshold stopping vs. budget-only stopping).

## 5. External Real-World Legal/Compliance Benchmarks
- **Required Experiment**: Evaluate EXACT-RAG on established public legal/policy QA benchmarks (e.g., ContractNLI, CUAD, PrivacyQA, or LegalBench subsets) adapted with exception/amendment splits.
