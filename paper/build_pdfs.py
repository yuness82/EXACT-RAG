import json
import textwrap
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages

PAPER_DIR = Path(__file__).resolve().parent
RESULTS_PATH = PAPER_DIR.parent / "benchmark" / "reports" / "sample_bilingual_v1_results.json"


def _new_page(figsize=(8.5, 11.0)):
    fig = plt.figure(figsize=figsize, dpi=150)
    ax = fig.add_axes([0.08, 0.06, 0.84, 0.88])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def _write_wrapped(ax, x, y, text, width=92, fontsize=9.5, fontweight="normal", color="#111827", line_h=0.019):
    lines = textwrap.wrap(text, width=width)
    for ln in lines:
        ax.text(x, y, ln, fontsize=fontsize, fontweight=fontweight, color=color, va="top", family="serif")
        y -= line_h
    return y


def build_main_pdf(data: dict, out_path: Path) -> None:
    with PdfPages(out_path) as pdf:
        # Page 1: Title, Abstract, Intro, Related Work, Problem Formulation
        fig, ax = _new_page()
        y = 0.98
        y = _write_wrapped(
            ax, 0.0, y,
            "EXACT-RAG: Exception-Aware Multi-Agent Retrieval-Augmented Generation Through Defeasibility-Driven Evidence Acquisition",
            width=68, fontsize=13.5, fontweight="bold", line_h=0.028
        )
        y -= 0.008
        y = _write_wrapped(ax, 0.0, y, "EXACT-RAG Research Engineering Team  |  December 2026", width=90, fontsize=9.5, color="#475569")
        y -= 0.015

        y = _write_wrapped(ax, 0.0, y, "Abstract", width=90, fontsize=11, fontweight="bold")
        abstract_txt = (
            "Conventional Retrieval-Augmented Generation (RAG) systems optimize retrieval for topical and semantic relevance. "
            "In rule-governed domains, high-confidence retrieved passages frequently state a general (prima facie) rule while omitting "
            "separate exceptions, restrictive clauses, temporal expirations, or superseding amendments. We present EXACT-RAG, an "
            "exception-aware multi-agent RAG framework built around defeasibility-driven evidence acquisition. A Defeater Discovery Agent "
            "transforms candidate rules into typed Defeasibility Obligations, and a central Defeasibility-Obligation Controller ranks "
            "unresolved obligations via Priority(O_i) = (Risk * EIG) / Cost, dispatching specialized agents (Exception Hunter, "
            "Applicability Verifier, Counterexample Agent, Precedence Resolver) in a stateful LangGraph workflow. On sample_bilingual_v1 "
            "(n=10, seed=42, deterministic offline mode), EXACT-RAG reduces False Positive Answer Rate from 0.600 (single-pass and debate "
            "baselines) and 0.400 (Standard Multi-Agent) to 0.000, while improving Applicability Accuracy from 0.100-0.300 to 0.500 and "
            "Answer Accuracy from 0.460-0.580 to 0.700 (p=0.104 paired t-test; p=0.219 Wilcoxon). Ablation confirms that removing "
            "Defeater Discovery collapses Applicability Accuracy to 0.100 and restores a 0.600 false-positive rate."
        )
        y = _write_wrapped(ax, 0.0, y, abstract_txt, width=96, fontsize=9.0, line_h=0.017)
        y -= 0.01
        y = _write_wrapped(
            ax, 0.0, y,
            "Keywords: Retrieval-Augmented Generation, Agentic RAG, Multi-Agent Systems, Evidence Acquisition, Defeasible Reasoning, Exception Detection.",
            width=96, fontsize=8.8, fontweight="bold", color="#334155", line_h=0.017
        )
        y -= 0.015

        y = _write_wrapped(ax, 0.0, y, "1. Introduction & Problem Formulation", width=90, fontsize=11, fontweight="bold")
        intro_txt = (
            "While RAG grounds LLM generation in external corpora (Lewis et al., 2020), existing reflective and corrective methods "
            "(Self-RAG, Asai et al., 2024; CRAG, Yan et al., 2024; Adaptive-RAG, Jeong et al., 2024; FLARE, Jiang et al., 2023) "
            "trigger extra retrieval only when relevance or confidence is low. In normative domains (Pollock, 1987; Prakken & Sartor, 2015), "
            "a high-confidence rule hit is only prima facie valid. EXACT-RAG models validity verification as budget-bounded resolution of "
            "typed Defeasibility Obligations O_i = <id, r, tau, intent, risk, eig, cost, status, E_i, H_i>."
        )
        y = _write_wrapped(ax, 0.0, y, intro_txt, width=96, fontsize=9.0, line_h=0.017)
        y -= 0.015

        # Embed Figure 1 (Architecture)
        img1 = mpimg.imread(PAPER_DIR / "figures" / "architecture_diagram.png")
        ax_img1 = fig.add_axes([0.08, 0.07, 0.84, 0.34])
        ax_img1.imshow(img1)
        ax_img1.axis("off")
        ax.text(0.5, 0.02, "Figure 1: EXACT-RAG LangGraph Architecture and Defeasibility-Obligation Controller Loop.",
                ha="center", fontsize=8.5, color="#334155", family="serif")
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: Experimental Results & Figure 2
        fig, ax = _new_page()
        y = 0.98
        y = _write_wrapped(ax, 0.0, y, "2. Experimental Setup & Quantitative Results", width=90, fontsize=11.5, fontweight="bold")
        setup_txt = (
            "Experiments ran on Python 3.13.17 (LangGraph 1.3.5, Qdrant Client 1.20.1 in-memory, rank-bm25 0.2.2, SciPy 1.18.1) "
            "with deterministic offline settings (llm_provider='mock', local_tfidf 384-d embeddings, heuristic_overlap reranker, seed=42, "
            "I_max=6, R_max=18) on sample_bilingual_v1 (9 English/Persian documents, 10 cases across 10 defeasibility categories)."
        )
        y = _write_wrapped(ax, 0.0, y, setup_txt, width=96, fontsize=9.0, line_h=0.017)
        y -= 0.015

        # Table 1
        ax.text(0.0, y, "Table 1: Quantitative Comparison on sample_bilingual_v1 (n=10, seed=42).", fontsize=9.5, fontweight="bold", family="serif")
        y -= 0.022
        header = f"{'Method':<24} {'Rec@8':>7} {'Prec@8':>7} {'AppAcc':>7} {'FPR':>7} {'AnsAcc':>7} {'Calls':>7} {'Lat(ms)':>8}"
        ax.text(0.0, y, header, fontsize=8.2, fontweight="bold", family="monospace")
        y -= 0.016
        for m, label in [
            ("naive_rag", "Naive RAG"),
            ("hybrid_rag", "Hybrid RAG"),
            ("hybrid_rerank", "Hybrid + Rerank"),
            ("self_rag_inspired", "Self-RAG-inspired"),
            ("crag_inspired", "CRAG-inspired"),
            ("standard_multi_agent", "Standard Multi-Agent"),
            ("multi_agent_debate", "Multi-Agent Debate"),
            ("exact_rag", "EXACT-RAG (Ours)"),
        ]:
            s = data["methods"][m]["summary"]
            line = (
                f"{label:<24} "
                f"{s['recall_at_k']['mean']:>7.3f} "
                f"{s['precision_at_k']['mean']:>7.3f} "
                f"{s['applicability_accuracy']['mean']:>7.3f} "
                f"{s['false_positive_rate']['mean']:>7.3f} "
                f"{s['answer_accuracy']['mean']:>7.3f} "
                f"{s['retrieval_calls']['mean']:>7.1f} "
                f"{s['latency_ms']['mean']:>8.1f}"
            )
            ax.text(0.0, y, line, fontsize=8.2, fontweight="bold" if m == "exact_rag" else "normal", family="monospace")
            y -= 0.016

        img2 = mpimg.imread(PAPER_DIR / "figures" / "baseline_comparison.png")
        ax_img2 = fig.add_axes([0.08, 0.14, 0.84, 0.36])
        ax_img2.imshow(img2)
        ax_img2.axis("off")
        ax.text(0.5, 0.07, "Figure 2: Applicability Accuracy, Answer Accuracy, and False Positive Rate across all eight methods.",
                ha="center", fontsize=8.5, color="#334155", family="serif")
        pdf.savefig(fig)
        plt.close(fig)

        # Page 3: Ablation Study, Limitations, Conclusion, References
        fig, ax = _new_page()
        y = 0.98
        y = _write_wrapped(ax, 0.0, y, "3. Ablation Study, Limitations, and Conclusion", width=90, fontsize=11.5, fontweight="bold")
        y -= 0.008
        ax.text(0.0, y, "Table 2: Component Ablation Study on sample_bilingual_v1 (n=10, seed=42).", fontsize=9.5, fontweight="bold", family="serif")
        y -= 0.022
        ab_header = f"{'Configuration':<28} {'AppAcc':>7} {'FPR':>7} {'DefRes':>7} {'Unres':>7} {'AnsAcc':>7} {'Calls':>7} {'Lat(ms)':>8}"
        ax.text(0.0, y, ab_header, fontsize=8.0, fontweight="bold", family="monospace")
        y -= 0.016
        for m, label in [
            ("exact_rag", "Full EXACT-RAG"),
            ("ablation_no_defeater", "w/o Defeater Discovery"),
            ("ablation_no_exception_hunter", "w/o Exception Hunter"),
            ("ablation_no_applicability", "w/o Applicability Verifier"),
            ("ablation_no_counterexample", "w/o Counterexample Agent"),
            ("ablation_no_precedence", "w/o Precedence Resolver"),
            ("ablation_no_risk_priority", "w/o Risk Priority (FIFO)"),
        ]:
            s = data["methods"][m]["summary"]
            line = (
                f"{label:<28} "
                f"{s['applicability_accuracy']['mean']:>7.3f} "
                f"{s['false_positive_rate']['mean']:>7.3f} "
                f"{s['defeasibility_resolution_rate']['mean']:>7.3f} "
                f"{s['unresolved_obligation_rate']['mean']:>7.3f} "
                f"{s['answer_accuracy']['mean']:>7.3f} "
                f"{s['retrieval_calls']['mean']:>7.1f} "
                f"{s['latency_ms']['mean']:>8.1f}"
            )
            ax.text(0.0, y, line, fontsize=8.0, family="monospace")
            y -= 0.016

        img3 = mpimg.imread(PAPER_DIR / "figures" / "ablation_study.png")
        ax_img3 = fig.add_axes([0.08, 0.36, 0.84, 0.30])
        ax_img3.imshow(img3)
        ax_img3.axis("off")

        y = 0.31
        disc = (
            "Discussion & Limitations: Removing Defeater Discovery collapses AppAcc to 0.100 (FPR=0.600). Risk-aware prioritization "
            "halves latency vs. FIFO (11.9 ms vs. 20.1 ms). Current limitations include offline mock LLM inference, small sample size "
            "(n=10, p=0.104), and 60% unresolved obligations under I_max=6. Future work will benchmark live Ollama/vLLM + BGE-M3 on 100+ cases."
        )
        y = _write_wrapped(ax, 0.0, y, disc, width=96, fontsize=8.8, line_h=0.016)
        y -= 0.012

        refs = [
            "References:",
            "[1] P. Lewis et al., 'Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks,' NeurIPS, 2020.",
            "[2] S. E. Robertson & H. Zaragoza, 'The Probabilistic Relevance Framework: BM25 and Beyond,' FnTIR, 2009.",
            "[3] A. Asai et al., 'Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection,' ICLR, 2024.",
            "[4] S.-Q. Yan et al., 'Corrective Retrieval Augmented Generation,' arXiv:2401.15884, 2024.",
            "[5] S. Jeong et al., 'Adaptive-RAG,' NAACL, 2024.  [6] Y. Du et al., 'Multiagent Debate,' ICML, 2024.",
            "[7] D. Edge et al., 'From Local to Global: GraphRAG,' arXiv:2404.16130, 2024.  [8] Z. Jiang et al., 'FLARE,' EMNLP, 2023.",
            "[9] J. Chen et al., 'M3-Embedding (BGE-M3),' ACL Findings, 2024.  [10] J. L. Pollock, 'Defeasible Reasoning,' CogSci, 1987.",
            "[11] H. Prakken & G. Sartor, 'Law and Logic: A Review from an Argumentation Perspective,' Artificial Intelligence, 2015.",
        ]
        for r in refs:
            y = _write_wrapped(ax, 0.0, y, r, width=102, fontsize=7.8, line_h=0.014)

        pdf.savefig(fig)
        plt.close(fig)


def build_supp_pdf(data: dict, out_path: Path) -> None:
    with PdfPages(out_path) as pdf:
        fig, ax = _new_page()
        y = 0.98
        y = _write_wrapped(ax, 0.0, y, "EXACT-RAG: Supplementary Materials", width=80, fontsize=14, fontweight="bold", line_h=0.025)
        y -= 0.015
        y = _write_wrapped(ax, 0.0, y, "A. Paired Statistical Tests (Applicability Accuracy, n=10, seed=42)", width=90, fontsize=11, fontweight="bold")
        for k, v in data["statistical_tests_applicability_accuracy"].items():
            ax.text(0.0, y, f"{k:<42} t-test p={v['p_value_ttest']:.5f}   wilcoxon p={v['p_value_wilcoxon']:.5f}",
                    fontsize=8.3, family="monospace")
            y -= 0.018

        y -= 0.02
        y = _write_wrapped(ax, 0.0, y, "B. Reproducibility Commands", width=90, fontsize=11, fontweight="bold")
        cmds = (
            "1. cd exact-rag/backend && .venv/Scripts/python.exe -m pytest tests/test_exact_rag.py -v\n"
            "2. cd exact-rag && backend/.venv/Scripts/python.exe benchmark/experiments/run_benchmark.py --dataset sample_bilingual_v1 --seed 42 --include-ablations"
        )
        for line in cmds.splitlines():
            y = _write_wrapped(ax, 0.0, y, line, width=96, fontsize=8.5, line_h=0.017)
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    build_main_pdf(data, PAPER_DIR / "EXACT_RAG_Paper.pdf")
    build_supp_pdf(data, PAPER_DIR / "supplementary_materials.pdf")
    print("Compiled EXACT_RAG_Paper.pdf and supplementary_materials.pdf")
