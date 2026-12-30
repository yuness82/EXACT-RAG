import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = Path(__file__).resolve().parents[1] / "exact-rag" / "benchmark" / "reports" / "sample_bilingual_v1_results.json"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
})


def _box(ax, x, y, w, h, title, sub="", fc="#f8fafc", ec="#0f172a", lw=1.2, fs=8.8):
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.10",
        facecolor=fc, edgecolor=ec, linewidth=lw
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h * (0.63 if sub else 0.5), title,
            ha="center", va="center", fontsize=fs, fontweight="bold", color="#0f172a")
    if sub:
        ax.text(x + w / 2, y + h * 0.27, sub,
                ha="center", va="center", fontsize=fs - 1.5, color="#475569")


def _arrow(ax, x1, y1, x2, y2, label="", color="#334155", rad=0.0):
    conn = f"arc3,rad={rad}" if rad != 0.0 else "arc3,rad=0.0"
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2, connectionstyle=conn))
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx, my + 0.12, label, ha="center", va="center", fontsize=7.5, color="#0f766e", fontweight="bold")


def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=300)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    _box(ax, 0.2, 2.2, 1.5, 0.9, "User Query", "EN / FA + Facts", fc="#e0f2fe", ec="#0284c7")
    _box(ax, 2.0, 2.2, 1.7, 0.9, "1. Query Analyzer", "CaseAnalysis", fc="#f1f5f9")
    _box(ax, 4.0, 2.2, 1.8, 0.9, "2. Rule Retrieval", "Hybrid + Rerank", fc="#f1f5f9")
    _box(ax, 6.1, 2.2, 2.0, 0.9, "3. Defeater Discovery", "8-Type Obligations", fc="#fef3c7", ec="#d97706")

    _box(ax, 4.0, 3.85, 2.6, 0.95, "Defeasibility-Obligation\nController", "Priority = (Risk*EIG*decay)/Cost", fc="#ccfbf1", ec="#0f766e", lw=1.6)
    _box(ax, 7.2, 3.85, 2.0, 0.95, "Evidence Repository", "Qdrant + SQL/PG", fc="#f1f5f9")
    _box(ax, 9.4, 2.2, 1.4, 0.9, "8. Answer Gen", "Grounded Status", fc="#dcfce7", ec="#16a34a", lw=1.4)

    _box(ax, 0.3, 0.35, 2.1, 0.85, "4. Exception Hunter", "Exclusions & Limits", fc="#fee2e2", ec="#dc2626")
    _box(ax, 2.8, 0.35, 2.2, 0.85, "5. Applicability Verifier", "Conditions & Dates", fc="#e0e7ff", ec="#4f46e5")
    _box(ax, 5.4, 0.35, 2.2, 0.85, "6. Counterexample Agent", "Contradictions", fc="#fae8ff", ec="#a21caf")
    _box(ax, 8.0, 0.35, 2.1, 0.85, "7. Precedence Resolver", "Amendments & Date", fc="#ffedd5", ec="#ea580c")

    _arrow(ax, 1.7, 2.65, 2.0, 2.65)
    _arrow(ax, 3.7, 2.65, 4.0, 2.65)
    _arrow(ax, 5.8, 2.65, 6.1, 2.65)
    _arrow(ax, 7.1, 3.1, 6.6, 4.1, "O_i")
    _arrow(ax, 6.6, 4.35, 7.2, 4.35)
    _arrow(ax, 5.3, 3.85, 1.35, 1.2)
    _arrow(ax, 5.3, 3.85, 3.9, 1.2)
    _arrow(ax, 5.3, 3.85, 6.5, 1.2)
    _arrow(ax, 5.3, 3.85, 9.05, 1.2)
    _arrow(ax, 6.6, 3.95, 9.4, 2.85, "Stop")

    ax.set_title("Figure 1: Overall EXACT-RAG LangGraph Architecture and Evidence Flow", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_architecture.png", dpi=300)
    plt.close(fig)


def make_fig2_controller_workflow() -> None:
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.8)
    ax.axis("off")

    _box(ax, 0.3, 3.5, 2.1, 0.85, "Check Stopping Policy", "Budgets, Risk, Empty=3", fc="#fef3c7", ec="#d97706")
    _box(ax, 3.1, 3.5, 2.3, 0.85, "Rank Unresolved O_i", "Priority = Risk*EIG/Cost", fc="#ccfbf1", ec="#0f766e")
    _box(ax, 6.1, 3.5, 2.2, 0.85, "Select O* & Transition", "UNRESOLVED -> SEARCHING", fc="#e0f2fe", ec="#0284c7")
    _box(ax, 6.1, 1.6, 2.2, 0.85, "Dispatch Worker Agent", "Deduplicate Queries", fc="#e0e7ff", ec="#4f46e5")
    _box(ax, 3.1, 1.6, 2.3, 0.85, "Update Evidence & State", "Append Transition H_i", fc="#f1f5f9")
    _box(ax, 0.3, 1.6, 2.1, 0.85, "Answer Generator", "Grounded Synthesis", fc="#dcfce7", ec="#16a34a")

    _arrow(ax, 2.4, 3.92, 3.1, 3.92, "Continue")
    _arrow(ax, 5.4, 3.92, 6.1, 3.92)
    _arrow(ax, 7.2, 3.5, 7.2, 2.45)
    _arrow(ax, 6.1, 2.02, 5.4, 2.02)
    _arrow(ax, 4.25, 2.45, 1.65, 3.5, "Next Iter", rad=0.15)
    _arrow(ax, 1.35, 3.5, 1.35, 2.45, "Stop")

    ax.set_title("Figure 2: Defeasibility-Obligation Controller Execution Flowchart", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_controller_workflow.png", dpi=300)
    plt.close(fig)


def make_fig3_state_transitions() -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.2), dpi=300)
    ax.set_xlim(0, 9.5)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    _box(ax, 0.4, 1.7, 1.8, 0.8, "UNRESOLVED", "Initial State", fc="#fef3c7", ec="#d97706")
    _box(ax, 3.2, 1.7, 1.8, 0.8, "SEARCHING", "Active Dispatch", fc="#e0f2fe", ec="#0284c7")
    _box(ax, 6.4, 3.1, 2.4, 0.75, "SUPPORTED", "No Defeater Found", fc="#dcfce7", ec="#16a34a")
    _box(ax, 6.4, 2.1, 2.4, 0.75, "DEFEATED", "Exception / Not Applicable", fc="#fee2e2", ec="#dc2626")
    _box(ax, 6.4, 1.1, 2.4, 0.75, "INCONCLUSIVE", "Insufficient / Conflict", fc="#f3e8ff", ec="#9333ea")
    _box(ax, 6.4, 0.1, 2.4, 0.75, "NOT_APPLICABLE", "Out of Scope", fc="#f1f5f9", ec="#64748b")

    _arrow(ax, 2.2, 2.1, 3.2, 2.1, "select_next")
    _arrow(ax, 5.0, 2.25, 6.4, 3.45)
    _arrow(ax, 5.0, 2.15, 6.4, 2.45)
    _arrow(ax, 5.0, 2.0, 6.4, 1.48)
    _arrow(ax, 5.0, 1.85, 6.4, 0.48)

    ax.set_title("Figure 3: Obligation Lifecycle State-Transition Diagram", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_state_transitions.png", dpi=300)
    plt.close(fig)


def make_fig4_worked_example() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=300)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.8)
    ax.axis("off")

    steps = [
        ("1. Query + Facts", "Contractual, 4 yrs service\nHousing allowance?", "#e0f2fe"),
        ("2. Rule Retrieval", "DOC_HR_001 Art. 4:\n>=3 yrs -> Eligible", "#f1f5f9"),
        ("3. Defeater Discovery", "Spawns O_1..O_4\n(EXCEPTION_EXISTS, etc.)", "#fef3c7"),
        ("4. Controller & Hunt", "Priority=1.70 -> Exception\nHunter queries exclusions", "#ccfbf1"),
        ("5. Defeat & Answer", "DOC_HR_002 Art. 2 found\nStatus: DEFEATED (FPR=0)", "#fee2e2"),
    ]
    for i, (t, s, c) in enumerate(steps):
        x = 0.25 + i * 2.05
        _box(ax, x, 2.0, 1.8, 1.4, t, s, fc=c, fs=8.3)
        if i < len(steps) - 1:
            _arrow(ax, x + 1.8, 2.7, x + 2.05, 2.7)

    ax.text(5.25, 0.9,
            "Actual Observed Execution (C02_HIDDEN_EXCEPTION): 4 retrieval calls, 13 agent executions, 11.44 ms,\n"
            "Recall@8 = 1.000, Citation Recall = 1.000, Applicability Accuracy = 1.000 (DEFEATED).",
            ha="center", va="center", fontsize=8.8, bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8fafc", edgecolor="#cbd5e1"))
    ax.set_title("Figure 4: End-to-End Worked Example (Case C02_HIDDEN_EXCEPTION)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_worked_example.png", dpi=300)
    plt.close(fig)


def make_fig5_baselines(data: dict) -> None:
    methods = [
        "naive_rag", "hybrid_rag", "hybrid_rerank", "self_rag_inspired",
        "crag_inspired", "standard_multi_agent", "multi_agent_debate", "exact_rag"
    ]
    labels = [
        "Naive\nRAG", "Hybrid\nRAG", "Hybrid+\nRerank", "Self-RAG\n(Insp.)",
        "CRAG\n(Insp.)", "Std Multi-\nAgent", "Multi-Agent\nDebate", "EXACT-\nRAG"
    ]
    app_m = [data["methods"][m]["summary"]["applicability_accuracy"]["mean"] for m in methods]
    app_lo = [m_val - data["methods"][m]["summary"]["applicability_accuracy"]["ci_low"] for m, m_val in zip(methods, app_m)]
    app_hi = [data["methods"][m]["summary"]["applicability_accuracy"]["ci_high"] - m_val for m, m_val in zip(methods, app_m)]

    fpr_m = [data["methods"][m]["summary"]["false_positive_rate"]["mean"] for m in methods]
    fpr_lo = [m_val - data["methods"][m]["summary"]["false_positive_rate"]["ci_low"] for m, m_val in zip(methods, fpr_m)]
    fpr_hi = [data["methods"][m]["summary"]["false_positive_rate"]["ci_high"] - m_val for m, m_val in zip(methods, fpr_m)]

    ans_m = [data["methods"][m]["summary"]["answer_accuracy"]["mean"] for m in methods]

    x = np.arange(len(methods))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10.5, 4.4), dpi=300)
    ax.bar(x - w, app_m, width=w, yerr=[app_lo, app_hi], capsize=3, label="Applicability Accuracy (95% CI) ↑", color="#0f766e")
    ax.bar(x, ans_m, width=w, label="Answer Accuracy ↑", color="#2563eb")
    ax.bar(x + w, fpr_m, width=w, yerr=[fpr_lo, fpr_hi], capsize=3, label="False Positive Rate (95% CI) ↓", color="#dc2626")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (0.0 – 1.0)")
    ax.set_title("Figure 5: Baseline Comparison with 95% Bootstrap CIs (sample_bilingual_v1, n=10)")
    ax.legend(frameon=True, loc="upper left", ncol=3, fontsize=8.2)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig5_baseline_comparison.png", dpi=300)
    plt.close(fig)


def make_fig6_ablations(data: dict) -> None:
    ablations = [
        "exact_rag", "ablation_no_defeater", "ablation_no_exception_hunter",
        "ablation_no_applicability", "ablation_no_counterexample",
        "ablation_no_precedence", "ablation_no_risk_priority"
    ]
    labels = [
        "Full EXACT-RAG", "w/o Defeater", "w/o Exc. Hunter",
        "w/o Applicability", "w/o Counterex.", "w/o Precedence", "w/o Risk Priority"
    ]
    app_m = [data["methods"][m]["summary"]["applicability_accuracy"]["mean"] for m in ablations]
    fpr_m = [data["methods"][m]["summary"]["false_positive_rate"]["mean"] for m in ablations]
    lat_m = [data["methods"][m]["summary"]["latency_ms"]["mean"] for m in ablations]
    calls_m = [data["methods"][m]["summary"]["retrieval_calls"]["mean"] for m in ablations]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=300)
    y = np.arange(len(ablations))

    ax1.barh(y - 0.18, app_m, height=0.34, label="Applicability Acc. ↑", color="#0f766e")
    ax1.barh(y + 0.18, fpr_m, height=0.34, label="False Positive Rate ↓", color="#dc2626")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 0.85)
    ax1.set_xlabel("Score")
    ax1.set_title("(a) Reliability Impact of Ablations")
    ax1.legend(fontsize=8, loc="lower right")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    ax2.barh(y - 0.18, lat_m, height=0.34, label="Latency (ms)", color="#2563eb")
    ax2.barh(y + 0.18, calls_m, height=0.34, label="Retrieval Calls", color="#d97706")
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(ablations))
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean Value")
    ax2.set_title("(b) Computational & Retrieval Overhead")
    ax2.legend(fontsize=8, loc="lower right")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle("Figure 6: Ablation and Efficiency Trade-Off Analysis (n=10, seed=42)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig6_ablation_study.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    make_fig1_architecture()
    make_fig2_controller_workflow()
    make_fig3_state_transitions()
    make_fig4_worked_example()
    make_fig5_baselines(data)
    make_fig6_ablations(data)
    print("Generated 6 figures in", OUT_DIR)
