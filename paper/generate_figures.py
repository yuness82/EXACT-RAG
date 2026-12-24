import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = Path(__file__).resolve().parents[1] / "benchmark" / "reports" / "sample_bilingual_v1_results.json"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
})


def make_architecture_figure() -> None:
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=300)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def box(x, y, w, h, title, sub="", fc="#f8fafc", ec="#0f172a", lw=1.2):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * (0.62 if sub else 0.5), title,
                ha="center", va="center", fontsize=9, fontweight="bold", color="#0f172a")
        if sub:
            ax.text(x + w / 2, y + h * 0.28, sub,
                    ha="center", va="center", fontsize=7.5, color="#475569")

    def arrow(x1, y1, x2, y2, label=""):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.2))
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, label,
                    ha="center", va="center", fontsize=7.5, color="#0f766e", fontweight="bold")

    # Pipeline boxes
    box(0.2, 2.2, 1.5, 0.9, "User Query", "EN / FA + Facts", fc="#e0f2fe", ec="#0284c7")
    box(2.1, 2.2, 1.7, 0.9, "1. Query Analyzer", "Entities & Scope", fc="#f1f5f9")
    box(4.2, 2.2, 1.7, 0.9, "2. Rule Retrieval", "Hybrid + Rerank", fc="#f1f5f9")
    box(6.3, 2.2, 1.9, 0.9, "3. Defeater Discovery", "Obligation Queue", fc="#fef3c7", ec="#d97706")

    box(4.2, 3.8, 2.3, 0.95, "Defeasibility-Obligation\nController", "Risk * EIG / Cost + Stop", fc="#ccfbf1", ec="#0f766e", lw=1.6)

    # Worker agents
    box(0.4, 0.4, 2.0, 0.85, "4. Exception Hunter", "Targeted Exclusions", fc="#fee2e2", ec="#dc2626")
    box(2.7, 0.4, 2.1, 0.85, "5. Applicability Verifier", "Conditions & Dates", fc="#e0e7ff", ec="#4f46e5")
    box(5.1, 0.4, 2.1, 0.85, "6. Counterexample Agent", "Contradictory Clauses", fc="#fae8ff", ec="#a21caf")
    box(7.5, 0.4, 2.0, 0.85, "7. Precedence Resolver", "Amendments & Date", fc="#ffedd5", ec="#ea580c")

    # Evidence Repo & Generator
    box(7.2, 3.8, 1.8, 0.95, "Evidence Repo", "Qdrant + SQL/PG", fc="#f1f5f9")
    box(9.3, 2.2, 1.5, 0.9, "8. Answer Gen", "Grounded Status", fc="#dcfce7", ec="#16a34a", lw=1.4)

    arrow(1.7, 2.65, 2.1, 2.65)
    arrow(3.8, 2.65, 4.2, 2.65)
    arrow(5.9, 2.65, 6.3, 2.65)
    arrow(7.25, 3.1, 6.5, 4.15, "O_i")
    arrow(6.5, 4.25, 7.2, 4.25)
    arrow(5.35, 3.8, 1.4, 1.25)
    arrow(5.35, 3.8, 3.75, 1.25)
    arrow(5.35, 3.8, 6.15, 1.25)
    arrow(5.35, 3.8, 8.5, 1.25)
    arrow(6.5, 4.0, 9.3, 2.85, "Stop")

    ax.set_title("EXACT-RAG Architecture and Defeasibility-Driven Evidence Acquisition Loop", fontsize=11, fontweight="bold", pad=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "architecture_diagram.png", dpi=300)
    plt.close(fig)


def make_baseline_figure(data: dict) -> None:
    methods = [
        "naive_rag", "hybrid_rag", "hybrid_rerank", "self_rag_inspired",
        "crag_inspired", "standard_multi_agent", "multi_agent_debate", "exact_rag"
    ]
    labels = [
        "Naive\nRAG", "Hybrid\nRAG", "Hybrid+\nRerank", "Self-RAG\n(Insp.)",
        "CRAG\n(Insp.)", "Std Multi-\nAgent", "Multi-Agent\nDebate", "EXACT-\nRAG"
    ]
    app_acc = [data["methods"][m]["summary"]["applicability_accuracy"]["mean"] for m in methods]
    ans_acc = [data["methods"][m]["summary"]["answer_accuracy"]["mean"] for m in methods]
    fpr = [data["methods"][m]["summary"]["false_positive_rate"]["mean"] for m in methods]

    x = np.arange(len(methods))
    w = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 4.2), dpi=300)
    b1 = ax.bar(x - w, app_acc, width=w, label="Applicability Accuracy ↑", color="#0f766e")
    b2 = ax.bar(x, ans_acc, width=w, label="Answer Accuracy ↑", color="#2563eb")
    b3 = ax.bar(x + w, fpr, width=w, label="False Positive Rate ↓", color="#dc2626")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("Score (0.0 – 1.0)")
    ax.set_title("Baseline Comparison on sample_bilingual_v1 (n = 10, seed = 42)")
    ax.legend(frameon=True, loc="upper left", ncol=3, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "baseline_comparison.png", dpi=300)
    plt.close(fig)


def make_ablation_figure(data: dict) -> None:
    ablations = [
        "exact_rag",
        "ablation_no_defeater",
        "ablation_no_exception_hunter",
        "ablation_no_applicability",
        "ablation_no_counterexample",
        "ablation_no_precedence",
        "ablation_no_risk_priority",
    ]
    labels = [
        "Full EXACT-RAG",
        "w/o Defeater",
        "w/o Exc. Hunter",
        "w/o Applicability",
        "w/o Counterex.",
        "w/o Precedence",
        "w/o Risk Priority",
    ]
    app_acc = [data["methods"][m]["summary"]["applicability_accuracy"]["mean"] for m in ablations]
    fpr = [data["methods"][m]["summary"]["false_positive_rate"]["mean"] for m in ablations]
    lat = [data["methods"][m]["summary"]["latency_ms"]["mean"] for m in ablations]
    calls = [data["methods"][m]["summary"]["retrieval_calls"]["mean"] for m in ablations]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.0), dpi=300)
    y = np.arange(len(ablations))

    ax1.barh(y - 0.18, app_acc, height=0.34, label="Applicability Acc. ↑", color="#0f766e")
    ax1.barh(y + 0.18, fpr, height=0.34, label="False Positive Rate ↓", color="#dc2626")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 0.8)
    ax1.set_xlabel("Score")
    ax1.set_title("(a) Reliability Impact of Component Ablation")
    ax1.legend(fontsize=8, loc="lower right")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    ax2.barh(y - 0.18, lat, height=0.34, label="Latency (ms)", color="#2563eb")
    ax2.barh(y + 0.18, calls, height=0.34, label="Retrieval Calls", color="#d97706")
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(ablations))
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean Value")
    ax2.set_title("(b) Efficiency & Retrieval Budget Overhead")
    ax2.legend(fontsize=8, loc="lower right")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "ablation_study.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    make_architecture_figure()
    make_baseline_figure(data)
    make_ablation_figure(data)
    print("Generated 3 figures in", FIG_DIR)
