import asyncio
import csv
import json
from pathlib import Path
from typing import Any

from app.core.config import Settings, get_settings
from app.core.llm import LLMClient
from app.core.text_utils import detect_language
from app.evaluation.baselines import BASELINE_DOCS, run_baseline
from app.evaluation.metrics import (
    compute_case_metrics,
    paired_significance_test,
    summarize_with_ci,
)
from app.ingestion.chunker import chunk_document
from app.ingestion.parser import ParsedPage
from app.models.schemas import DocumentMetadata, QueryRequest
from app.retrieval.hybrid_retriever import HybridRetriever


def load_dataset(dataset_name: str) -> dict[str, Any]:
    candidates = [
        Path(f"benchmark/datasets/{dataset_name}.json"),
        Path(f"../benchmark/datasets/{dataset_name}.json"),
        Path(f"data/datasets/{dataset_name}.json"),
    ]
    for p in candidates:
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Dataset '{dataset_name}' not found in {candidates}")


async def _run_benchmark_async(
    dataset_name: str,
    methods: list[str],
    seed: int = 42,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    dataset = load_dataset(dataset_name)
    settings = Settings(qdrant_in_memory=True, llm_provider="mock")
    retriever = HybridRetriever(settings=settings)
    llm = LLMClient(settings)

    for doc in dataset["corpus"]:
        text = doc["text"]
        meta = DocumentMetadata(
            document_id=doc["document_id"],
            title=doc["title"],
            doc_type=doc.get("doc_type", "policy"),
            effective_from=doc.get("effective_from"),
            effective_to=doc.get("effective_to"),
            authority=doc.get("authority"),
            organizational_scope=doc.get("organizational_scope"),
            language=doc.get("language") or detect_language(text),
        )
        pages = [ParsedPage(page_number=1, text=text, start_offset=0, end_offset=len(text))]
        chunks = chunk_document(text, pages, meta)
        retriever.index_chunks(chunks)

    results_by_method: dict[str, Any] = {}
    per_case_accuracy: dict[str, list[float]] = {}

    for method in methods:
        case_metrics_list: list[dict[str, float]] = []
        case_details: list[dict[str, Any]] = []
        for case in dataset["cases"]:
            req = QueryRequest(
                query=case["query"],
                language=case.get("language", "auto"),
                case_facts=case.get("case_facts", {}),
            )
            resp = await run_baseline(method, req, retriever, llm, settings)
            m = compute_case_metrics(resp, case)
            case_metrics_list.append(m)
            case_details.append(
                {
                    "case_id": case["case_id"],
                    "category": case["category"],
                    "predicted_status": resp.answer.verification_status.value,
                    "gold_status": case["gold_answer_status"],
                    "metrics": m,
                }
            )
        per_case_accuracy[method] = [m["applicability_accuracy"] for m in case_metrics_list]
        results_by_method[method] = {
            "description": BASELINE_DOCS.get(method, method),
            "summary": summarize_with_ci(case_metrics_list, seed=seed),
            "cases": case_details,
        }

    significance: dict[str, Any] = {}
    if "exact_rag" in per_case_accuracy:
        exact_scores = per_case_accuracy["exact_rag"]
        for method, scores in per_case_accuracy.items():
            if method != "exact_rag":
                significance[f"exact_rag_vs_{method}"] = paired_significance_test(
                    scores, exact_scores
                )

    payload = {
        "dataset": dataset_name,
        "seed": seed,
        "num_cases": len(dataset["cases"]),
        "methods": results_by_method,
        "statistical_tests_applicability_accuracy": significance,
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / f"{dataset_name}_results.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        _export_csv(payload, output_dir / f"{dataset_name}_summary.csv")

    return payload


def _export_csv(payload: dict[str, Any], csv_path: Path) -> None:
    rows: list[dict[str, Any]] = []
    for method, data in payload["methods"].items():
        row: dict[str, Any] = {"method": method}
        for metric_name, stats_dict in data["summary"].items():
            row[metric_name] = stats_dict["mean"]
        rows.append(row)
    if not rows:
        return
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_benchmark_suite(
    dataset_name: str = "sample_bilingual_v1",
    methods: list[str] | None = None,
    seed: int = 42,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    target_methods = methods or [
        "naive_rag",
        "hybrid_rag",
        "hybrid_rerank",
        "self_rag_inspired",
        "crag_inspired",
        "standard_multi_agent",
        "multi_agent_debate",
        "exact_rag",
    ]
    return asyncio.run(
        _run_benchmark_async(dataset_name, target_methods, seed=seed, output_dir=output_dir)
    )
