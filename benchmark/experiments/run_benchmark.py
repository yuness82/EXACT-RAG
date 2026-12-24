"""CLI script to run all 8 baselines and 7 ablation configurations on the benchmark."""

import argparse
import sys
from pathlib import Path

# Allow running from exact-rag/ root
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from app.evaluation.runner import run_benchmark_suite  # noqa: E402


ALL_BASELINES = [
    "naive_rag",
    "hybrid_rag",
    "hybrid_rerank",
    "self_rag_inspired",
    "crag_inspired",
    "standard_multi_agent",
    "multi_agent_debate",
    "exact_rag",
]

ALL_ABLATIONS = [
    "ablation_no_defeater",
    "ablation_no_exception_hunter",
    "ablation_no_applicability",
    "ablation_no_counterexample",
    "ablation_no_precedence",
    "ablation_no_risk_priority",
    "exact_rag",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EXACT-RAG benchmark & ablations.")
    parser.add_argument("--dataset", default="sample_bilingual_v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-ablations", action="store_true")
    parser.add_argument("--output-dir", default="benchmark/reports")
    args = parser.parse_args()

    methods = list(ALL_BASELINES)
    if args.include_ablations:
        for m in ALL_ABLATIONS:
            if m not in methods:
                methods.append(m)

    results = run_benchmark_suite(
        dataset_name=args.dataset,
        methods=methods,
        seed=args.seed,
        output_dir=Path(args.output_dir),
    )

    print(f"\n=== EXACT-RAG Benchmark ({args.dataset}, n={results['num_cases']}, seed={args.seed}) ===")
    header = f"{'Method':<28} {'AppAcc':>8} {'ExcRec':>8} {'CtrRec':>8} {'FPR':>8} {'CitRec':>8} {'Lat(ms)':>9}"
    print(header)
    print("-" * len(header))
    for method, data in results["methods"].items():
        s = data["summary"]
        print(
            f"{method:<28} "
            f"{s['applicability_accuracy']['mean']:>8.3f} "
            f"{s['exception_recall']['mean']:>8.3f} "
            f"{s['counterevidence_recall']['mean']:>8.3f} "
            f"{s['false_positive_rate']['mean']:>8.3f} "
            f"{s['citation_recall']['mean']:>8.3f} "
            f"{s['latency_ms']['mean']:>9.1f}"
        )


if __name__ == "__main__":
    main()
