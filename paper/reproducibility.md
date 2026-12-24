# EXACT-RAG Reproducibility Guide

## 1. Environment & Dependencies
- **OS**: Windows / Linux (Docker)
- **Python**: 3.11+ (tested on CPython 3.13.17)
- **Node.js**: 22.x (tested on v22.23.2)
- **Pinned/Compatible Dependencies**: `exact-rag/backend/requirements.txt`

## 2. Exact Commands to Reproduce All Paper Results

### Step 1: Install Backend & Run Automated Tests
```bash
cd exact-rag/backend
uv venv .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
.venv/Scripts/python.exe -m pytest tests/test_exact_rag.py -v
```
Expected result: `8 passed`.

### Step 2: Run Benchmark & Ablations (`seed=42`)
```bash
cd exact-rag
backend/.venv/Scripts/python.exe benchmark/experiments/run_benchmark.py --dataset sample_bilingual_v1 --seed 42 --include-ablations
```
Outputs:
- `benchmark/reports/sample_bilingual_v1_results.json`
- `benchmark/reports/sample_bilingual_v1_summary.csv`

### Step 3: Regenerate Publication Figures
```bash
cd exact-rag
python paper/generate_figures.py
```
Outputs in `paper/figures/`: `architecture_diagram.png`, `baseline_comparison.png`, `ablation_study.png`.
