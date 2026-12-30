import json
import textwrap
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages

RESULT_DIR = Path(__file__).resolve().parent
FIG_DIR = RESULT_DIR / "figures"
RESULTS_PATH = RESULT_DIR.parent / "exact-rag" / "benchmark" / "reports" / "sample_bilingual_v1_results.json"


def _new_page():
    fig = plt.figure(figsize=(8.5, 11.0), dpi=150)
    ax = fig.add_axes([0.07, 0.05, 0.86, 0.90])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def _write(ax, x, y, text, width=96, fs=9.0, fw="normal", col="#111827", lh=0.0165):
    for ln in textwrap.wrap(text, width=width):
        ax.text(x, y, ln, fontsize=fs, fontweight=fw, color=col, va="top", family="serif")
        y -= lh
    return y


def _embed_fig(fig, img_name: str, rect: list[float], caption: str, ax, cap_y: float) -> None:
    img = mpimg.imread(FIG_DIR / img_name)
    axi = fig.add_axes(rect)
    axi.imshow(img)
    axi.axis("off")
    ax.text(0.5, cap_y, caption, ha="center", fontsize=8.3, color="#334155", family="serif", style="italic")


def build_pdf(data: dict) -> None:
    out_pdf = RESULT_DIR / "EXACT_RAG_Revised_Paper.pdf"
    with PdfPages(out_pdf) as pdf:
        # Page 1: Title, Abstract, 1. Introduction, 2. Theoretical Background
        fig, ax = _new_page()
        y = 0.985
        y = _write(ax, 0.0, y,
                   "EXACT-RAG: Exception-Aware Multi-Agent Retrieval-Augmented Generation Through Defeasibility-Driven Evidence Acquisition",
                   width=66, fs=13.0, fw="bold", lh=0.025)
        y -= 0.005
        y = _write(ax, 0.0, y, "EXACT-RAG Research Engineering Team  |  Revised Manuscript  |  December 2026", width=96, fs=9.0, col="#475569")
        y -= 0.012
        y = _write(ax, 0.0, y, "Abstract", width=96, fs=10.5, fw="bold")
        y = _write(ax, 0.0, y,
                   "Conventional RAG systems optimize retrieval for topical and semantic relevance, frequently retrieving a general (prima facie) rule "
                   "while omitting separate exceptions, restrictive clauses, expired dates, or superseding amendments. We present EXACT-RAG, an "
                   "exception-aware multi-agent RAG framework centered on defeasibility-driven evidence acquisition. A Defeater Discovery Agent transforms "
                   "candidate rules into typed Defeasibility Obligations, and a Defeasibility-Obligation Controller ranks them via Priority(O_i) = "
                   "(Risk * EIG * (1 + 0.5|Q_i|)^-1) / max(0.1, Cost), dispatching Exception Hunter, Applicability Verifier, Counterexample Agent, and "
                   "Precedence Resolver within a stateful LangGraph workflow. On sample_bilingual_v1 (n=10, seed=42, deterministic offline mode with mock LLM "
                   "and local_tfidf embeddings), EXACT-RAG reduces False Positive Answer Rate from 0.600 (95% CI [0.300, 0.900]) to 0.000 ([0.000, 0.000]), "
                   "improves Applicability Accuracy from 0.100-0.300 to 0.500 ([0.200, 0.800]), and improves Answer Accuracy from 0.460-0.580 to 0.700 "
                   "([0.520, 0.880]; p=0.10389 t-test, p=0.21875 Wilcoxon). Removing Defeater Discovery collapses AppAcc to 0.100 and restores FPR=0.600.",
                   width=100, fs=8.8, lh=0.0155)
        y -= 0.008
        y = _write(ax, 0.0, y,
                   "Keywords: Retrieval-Augmented Generation, Agentic RAG, Multi-Agent Systems, Evidence Acquisition, Defeasible Reasoning, Exception Detection.",
                   width=100, fs=8.5, fw="bold", col="#334155")
        y -= 0.012
        y = _write(ax, 0.0, y, "1. Introduction", width=96, fs=10.5, fw="bold")
        y = _write(ax, 0.0, y,
                   "Retrieval-Augmented Generation (RAG) mitigates unsupported LLM generation [1], yet existing pipelines equate semantic relevance with "
                   "evidential validity. In normative domains (HR policy, compliance, law), retrieving a general rule is distinct from verifying its "
                   "applicability: exceptions, expired dates, scope mismatches, and amendments often reside in separate passages. Contributions: (C1) "
                   "Defeasibility-Obligation Controller; (C2) 8-agent LangGraph architecture with Pydantic schemas and prompt-injection isolation; "
                   "(C3) Bilingual EN/FA structure-aware ingestion and Qdrant+BM25 retrieval; (C4) Reproducible 8-baseline and 7-ablation benchmark.",
                   width=100, fs=8.8, lh=0.0155)
        y -= 0.010
        y = _write(ax, 0.0, y, "2. Theoretical Background & 3. Related Work", width=96, fs=10.5, fw="bold")
        y = _write(ax, 0.0, y,
                   "Grounded in Pollock [10] and Prakken & Sartor [11], EXACT-RAG models rebutting defeaters (contradictory/superseding rules) and "
                   "undercutting defeaters (exceptions, expired dates, scope limits) in non-monotonic corpora. Unlike Self-RAG [3], CRAG [4], "
                   "Adaptive-RAG [5], and FLARE [8]—which trigger extra retrieval only on low confidence or low relevance—or Multi-Agent Debate [6] "
                   "(ungrounded critique over fixed context) and GraphRAG [7] (global summarization), EXACT-RAG spawns corpus-grounded defeasibility "
                   "obligations on every high-confidence candidate rule.",
                   width=100, fs=8.8, lh=0.0155)
        _embed_fig(fig, "fig1_architecture.png", [0.07, 0.06, 0.86, 0.31],
                   "Figure 1: Overall EXACT-RAG LangGraph architecture and evidence flow.", ax, 0.01)
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: 4. Problem Formulation, 5. Architecture, 6. Controller Algorithm + Figs 2 & 3
        fig, ax = _new_page()
        y = 0.985
        y = _write(ax, 0.0, y, "4. Problem Definition, 5. Architecture, & 6. Controller Algorithm", width=96, fs=10.5, fw="bold")
        y = _write(ax, 0.0, y,
                   "Each obligation O_i = <id_i, r_i, tau_i, intent_i, rho_i, g_i, c_i, sigma_i, E_i, H_i> targets rule r_i with type tau_i in "
                   "{EXCEPTION_EXISTS, APPLICABILITY_RESTRICTED, TEMPORAL_INVALIDITY, SUPERSEDED_RULE, CONTRADICTORY_EVIDENCE, MISSING_PREREQUISITE, "
                   "SCOPE_MISMATCH, AUTHORITY_CONFLICT}. Priority(O_i) = (rho_i * g_i * (1 + 0.5|Q_i|)^-1) / max(0.1, c_i), using uncalibrated heuristic "
                   "defaults (rho in [0.72, 0.90], g in [0.70, 0.85], c in [0.30, 0.50]). StoppingPolicy halts on budget exhaustion (I_max=6, R_max=18, "
                   "K_max=24000, T_max=90s), irreconcilable conflict, 3 empty rounds, or remaining risk < 0.35 with no critical obligation (>=0.65).",
                   width=100, fs=8.8, lh=0.0155)
        _embed_fig(fig, "fig2_controller_workflow.png", [0.08, 0.45, 0.84, 0.35],
                   "Figure 2: Defeasibility-Obligation Controller execution flowchart.", ax, 0.42)
        _embed_fig(fig, "fig3_state_transitions.png", [0.08, 0.06, 0.84, 0.32],
                   "Figure 3: Obligation lifecycle state-transition diagram.", ax, 0.01)
        pdf.savefig(fig)
        plt.close(fig)

        # Page 3: 7. Worked Example + Fig 4 + 8. Methodology & Metrics
        fig, ax = _new_page()
        y = 0.985
        y = _write(ax, 0.0, y, "7. Worked Example (C02_HIDDEN_EXCEPTION) & 8. Methodology", width=96, fs=10.5, fw="bold")
        y = _write(ax, 0.0, y,
                   "Query: 'Is a contractual employee with 4 years of service eligible for the annual housing allowance?' (service_years=4, "
                   "employment_type='contractual'). Rule Retrieval finds DOC_HR_001 Art. 4 (>=3 yrs -> Eligible). Defeater Discovery spawns "
                   "EXCEPTION_EXISTS (Priority=1.70). Exception Hunter retrieves DOC_HR_002 Art. 2 (contractual employees excluded). Obligation "
                   "transitions to DEFEATED; Answer Generator outputs DEFEATED (Recall@8=1.0, CitRec=1.0, AppAcc=1.0, 4 calls, 13 executions, 11.44 ms).",
                   width=100, fs=8.8, lh=0.0155)
        _embed_fig(fig, "fig4_worked_example.png", [0.07, 0.48, 0.86, 0.34],
                   "Figure 4: End-to-end worked example trace for C02_HIDDEN_EXCEPTION.", ax, 0.45)
        y = 0.41
        y = _write(ax, 0.0, y, "Experimental Setup & Metric Equations", width=96, fs=10.0, fw="bold")
        y = _write(ax, 0.0, y,
                   "Environment: Python 3.13.17, LangGraph 1.3.5, Qdrant Client 1.20.1 (in-memory), rank-bm25 0.2.2, SciPy 1.18.1, deterministic "
                   "offline mode (llm_provider='mock', local_tfidf 384-d embeddings, heuristic_overlap reranker, seed=42) on sample_bilingual_v1 "
                   "(9 docs: 7 EN, 2 FA; 10 cases). Metrics: Answer Accuracy = 0.6*AppAcc + 0.4*CitRec; FPR = 1[gold in {DEFEATED, INSUFFICIENT} and pred==SUPPORTED].",
                   width=100, fs=8.8, lh=0.0155)
        pdf.savefig(fig)
        plt.close(fig)

        # Page 4: 9. Experimental Results (Table 2 + Fig 5)
        fig, ax = _new_page()
        y = 0.985
        y = _write(ax, 0.0, y, "9. Experimental Results", width=96, fs=10.5, fw="bold")
        ax.text(0.0, y - 0.01, "Table 2: Baseline comparison on sample_bilingual_v1 (n=10, seed=42, deterministic offline mode).",
                fontsize=8.8, fontweight="bold", family="serif")
        y -= 0.032
        hdr = f"{'Method':<22} {'Rec@8':>6} {'Prec@8':>7} {'AppAcc [95% CI]':>18} {'FPR [95% CI]':>18} {'AnsAcc':>7} {'Calls':>6} {'Lat(ms)':>8}"
        ax.text(0.0, y, hdr, fontsize=7.6, fontweight="bold", family="monospace")
        y -= 0.016
        for m, lbl in [
            ("naive_rag", "Naive RAG"), ("hybrid_rag", "Hybrid RAG"), ("hybrid_rerank", "Hybrid + Rerank"),
            ("self_rag_inspired", "Self-RAG-inspired"), ("crag_inspired", "CRAG-inspired"),
            ("standard_multi_agent", "Standard Multi-Agent"), ("multi_agent_debate", "Multi-Agent Debate"),
            ("exact_rag", "EXACT-RAG (Ours)"),
        ]:
            s = data["methods"][m]["summary"]
            app_ci = f"{s['applicability_accuracy']['mean']:.3f} [{s['applicability_accuracy']['ci_low']:.2f},{s['applicability_accuracy']['ci_high']:.2f}]"
            fpr_ci = f"{s['false_positive_rate']['mean']:.3f} [{s['false_positive_rate']['ci_low']:.2f},{s['false_positive_rate']['ci_high']:.2f}]"
            row = f"{lbl:<22} {s['recall_at_k']['mean']:>6.3f} {s['precision_at_k']['mean']:>7.3f} {app_ci:>18} {fpr_ci:>18} {s['answer_accuracy']['mean']:>7.3f} {s['retrieval_calls']['mean']:>6.1f} {s['latency_ms']['mean']:>8.1f}"
            ax.text(0.0, y, row, fontsize=7.6, fontweight="bold" if m == "exact_rag" else "normal", family="monospace")
            y -= 0.0155
        _embed_fig(fig, "fig5_baseline_comparison.png", [0.07, 0.14, 0.86, 0.36],
                   "Figure 5: Baseline comparison with 95% bootstrap confidence intervals.", ax, 0.08)
        y = 0.05
        y = _write(ax, 0.0, y,
                   "EXACT-RAG reduces FPR from 0.600 to 0.000 and raises AppAcc to 0.500 (p=0.10389 t-test; p=0.21875 Wilcoxon at n=10).",
                   width=100, fs=8.5, lh=0.015)
        pdf.savefig(fig)
        plt.close(fig)

        # Page 5: 10. Ablation, 11. Discussion, 12. Limitations, 13. Conclusion, References
        fig, ax = _new_page()
        y = 0.985
        y = _write(ax, 0.0, y, "10. Ablation Study, 11. Discussion, 12. Limitations, & 13. Conclusion", width=96, fs=10.5, fw="bold")
        ax.text(0.0, y - 0.008, "Table 3: Component ablation study on sample_bilingual_v1 (n=10, seed=42).",
                fontsize=8.8, fontweight="bold", family="serif")
        y -= 0.028
        ahdr = f"{'Configuration':<28} {'AppAcc':>7} {'FPR':>7} {'DefRes':>7} {'Unres':>7} {'AnsAcc':>7} {'Calls':>6} {'Lat(ms)':>8}"
        ax.text(0.0, y, ahdr, fontsize=7.6, fontweight="bold", family="monospace")
        y -= 0.015
        for m, lbl in [
            ("exact_rag", "Full EXACT-RAG"), ("ablation_no_defeater", "w/o Defeater Discovery"),
            ("ablation_no_exception_hunter", "w/o Exception Hunter"), ("ablation_no_applicability", "w/o Applicability Verifier"),
            ("ablation_no_counterexample", "w/o Counterexample Agent"), ("ablation_no_precedence", "w/o Precedence Resolver"),
            ("ablation_no_risk_priority", "w/o Risk Priority (FIFO)"),
        ]:
            s = data["methods"][m]["summary"]
            row = f"{lbl:<28} {s['applicability_accuracy']['mean']:>7.3f} {s['false_positive_rate']['mean']:>7.3f} {s['defeasibility_resolution_rate']['mean']:>7.3f} {s['unresolved_obligation_rate']['mean']:>7.3f} {s['answer_accuracy']['mean']:>7.3f} {s['retrieval_calls']['mean']:>6.1f} {s['latency_ms']['mean']:>8.1f}"
            ax.text(0.0, y, row, fontsize=7.6, family="monospace")
            y -= 0.015
        _embed_fig(fig, "fig6_ablation_study.png", [0.07, 0.38, 0.86, 0.30],
                   "Figure 6: Ablation impact on reliability and computational overhead.", ax, 0.35)
        y = 0.31
        y = _write(ax, 0.0, y,
                   "Discussion & Limitations: Removing Defeater Discovery collapses AppAcc to 0.100 (FPR=0.600). FIFO and w/o Exception Hunter scored "
                   "0.600 AppAcc on n=10 (FIFO used 6.0 calls / 20.1 ms vs 4.2 calls / 11.9 ms). Limitations: mock LLM mode, n=10 (p>0.05), 60% "
                   "unresolved obligations under I_max=6, and Precision@8 drop (0.199). Future work: live Ollama/vLLM + BAAI/bge-m3 on 100+ cases.",
                   width=100, fs=8.5, lh=0.0145)
        y -= 0.008
        refs = [
            "References: [1] Lewis et al., NeurIPS 2020. [2] Robertson & Zaragoza, FnTIR 2009. [3] Asai et al., ICLR 2024. "
            "[4] Yan et al., arXiv:2401.15884, 2024. [5] Jeong et al., NAACL 2024. [6] Du et al., ICML 2024. "
            "[7] Edge et al., arXiv:2404.16130, 2024. [8] Jiang et al., EMNLP 2023. [9] Chen et al., ACL Findings 2024. "
            "[10] Pollock, Cognitive Science 1987. [11] Prakken & Sartor, Artificial Intelligence 2015."
        ]
        for r in refs:
            y = _write(ax, 0.0, y, r, width=104, fs=7.8, lh=0.0135)
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    build_pdf(data)
    print("Compiled EXACT_RAG_Revised_Paper.pdf")
