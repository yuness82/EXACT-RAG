import math
from typing import Any
import numpy as np
from scipy import stats

from app.models.schemas import AnswerStatus, EvidenceType, ObligationStatus, QueryResponse


def compute_retrieval_metrics(
    retrieved_doc_ids: list[str], gold_doc_ids: set[str], k: int = 5
) -> dict[str, float]:
    """Compute Recall@K, Precision@K, MRR, and nDCG@K for a single query."""
    if not gold_doc_ids:
        return {"recall_at_k": 1.0 if not retrieved_doc_ids else 0.0, "precision_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}

    top_k = retrieved_doc_ids[:k]
    unique_top_k = list(dict.fromkeys(top_k))
    hits = [1 if d in gold_doc_ids else 0 for d in unique_top_k]

    recall = len(set(unique_top_k) & gold_doc_ids) / len(gold_doc_ids)
    precision = sum(hits) / max(1, len(unique_top_k))
    mrr = 0.0
    for idx, h in enumerate(hits, start=1):
        if h == 1:
            mrr = 1.0 / idx
            break

    dcg = sum(h / math.log2(idx + 1) for idx, h in enumerate(hits, start=1))
    ideal_len = min(len(gold_doc_ids), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_len + 1))
    ndcg = dcg / idcg if idcg > 0 else 0.0

    return {
        "recall_at_k": round(recall, 4),
        "precision_at_k": round(precision, 4),
        "mrr": round(mrr, 4),
        "ndcg_at_k": round(ndcg, 4),
    }


def compute_case_metrics(
    response: QueryResponse,
    case: dict[str, Any],
    cost_per_1k_tokens: float = 0.0005,
) -> dict[str, float]:
    """Compute retrieval, task-specific defeasibility, answer, and efficiency metrics."""
    gold_supp = set(case.get("gold_supporting_docs", []))
    gold_exc = set(case.get("gold_exception_docs", []))
    gold_ctr = set(case.get("gold_counter_docs", []))
    gold_all = gold_supp | gold_exc | gold_ctr

    retrieved_docs = [e.document_id for e in response.evidence]
    ret = compute_retrieval_metrics(retrieved_docs, gold_all, k=8)

    exc_docs = {
        e.document_id
        for e in response.evidence
        if e.evidence_type in (EvidenceType.EXCEPTION, EvidenceType.RESTRICTION)
    }
    ctr_docs = {
        e.document_id
        for e in response.evidence
        if e.evidence_type in (EvidenceType.COUNTEREVIDENCE, EvidenceType.EXCEPTION)
    }
    all_ret_set = set(retrieved_docs)

    exception_recall = (
        len(all_ret_set & gold_exc) / len(gold_exc) if gold_exc else 1.0
    )
    exception_precision = (
        len(exc_docs & gold_exc) / len(exc_docs) if exc_docs else (1.0 if not gold_exc else 0.0)
    )
    counter_recall = (
        len(all_ret_set & gold_ctr) / len(gold_ctr) if gold_ctr else 1.0
    )

    pred_status = response.answer.verification_status.value
    gold_status = case["gold_answer_status"]
    applicability_acc = 1.0 if pred_status == gold_status else 0.0

    false_positive = (
        1.0
        if gold_status in (AnswerStatus.DEFEATED.value, AnswerStatus.INSUFFICIENT_EVIDENCE.value)
        and pred_status == AnswerStatus.SUPPORTED.value
        else 0.0
    )

    obligations = response.obligations
    if obligations:
        resolved = sum(
            1
            for o in obligations
            if o.status
            in (
                ObligationStatus.SUPPORTED,
                ObligationStatus.DEFEATED,
                ObligationStatus.NOT_APPLICABLE,
            )
        )
        unresolved = sum(1 for o in obligations if o.status == ObligationStatus.UNRESOLVED)
        def_res_rate = resolved / len(obligations)
        unres_rate = unresolved / len(obligations)
    else:
        def_res_rate = 0.0
        unres_rate = 0.0

    cited_docs = {c.document_id for c in response.answer.citations}
    cit_prec = len(cited_docs & gold_all) / len(cited_docs) if cited_docs else (1.0 if not gold_all else 0.0)
    cit_rec = len(cited_docs & gold_all) / len(gold_all) if gold_all else 1.0

    faithfulness = 1.0 if (not response.answer.citations or all(c.document_id in all_ret_set for c in response.answer.citations)) else 0.0
    tokens = float(response.metrics.get("tokens_used", 0))

    return {
        **ret,
        "exception_recall": round(exception_recall, 4),
        "exception_precision": round(exception_precision, 4),
        "counterevidence_recall": round(counter_recall, 4),
        "applicability_accuracy": applicability_acc,
        "false_positive_rate": false_positive,
        "defeasibility_resolution_rate": round(def_res_rate, 4),
        "unresolved_obligation_rate": round(unres_rate, 4),
        "citation_precision": round(cit_prec, 4),
        "citation_recall": round(cit_rec, 4),
        "faithfulness": faithfulness,
        "answer_accuracy": round(0.6 * applicability_acc + 0.4 * cit_rec, 4),
        "latency_ms": float(response.metrics.get("latency_ms", 0.0)),
        "tokens_per_query": tokens,
        "retrieval_calls": float(response.metrics.get("retrieval_calls", 0)),
        "agent_executions": float(response.metrics.get("agent_executions", 0)),
        "estimated_cost_usd": round((tokens / 1000.0) * cost_per_1k_tokens, 6),
    }


def summarize_with_ci(
    per_case_metrics: list[dict[str, float]], seed: int = 42, n_boot: int = 500
) -> dict[str, dict[str, float]]:
    """Compute mean and 95% bootstrap confidence interval for each metric."""
    if not per_case_metrics:
        return {}
    rng = np.random.default_rng(seed)
    keys = list(per_case_metrics[0].keys())
    summary: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = np.array([m[k] for m in per_case_metrics], dtype=float)
        mean_val = float(np.mean(vals))
        if len(vals) > 1 and np.std(vals) > 0:
            boots = [
                float(np.mean(rng.choice(vals, size=len(vals), replace=True)))
                for _ in range(n_boot)
            ]
            ci_low, ci_high = np.percentile(boots, [2.5, 97.5])
        else:
            ci_low, ci_high = mean_val, mean_val
        summary[k] = {
            "mean": round(mean_val, 4),
            "ci_low": round(float(ci_low), 4),
            "ci_high": round(float(ci_high), 4),
        }
    return summary


def paired_significance_test(
    baseline_scores: list[float], exact_scores: list[float]
) -> dict[str, float]:
    """Paired t-test and Wilcoxon signed-rank test between baseline and EXACT-RAG."""
    if len(baseline_scores) < 2 or len(baseline_scores) != len(exact_scores):
        return {"p_value_ttest": 1.0, "p_value_wilcoxon": 1.0}
    diff = np.array(exact_scores) - np.array(baseline_scores)
    if np.all(diff == 0):
        return {"p_value_ttest": 1.0, "p_value_wilcoxon": 1.0}
    _, p_t = stats.ttest_rel(exact_scores, baseline_scores)
    try:
        _, p_w = stats.wilcoxon(exact_scores, baseline_scores)
    except ValueError:
        p_w = 1.0
    return {
        "p_value_ttest": round(float(p_t), 5),
        "p_value_wilcoxon": round(float(p_w), 5),
    }
