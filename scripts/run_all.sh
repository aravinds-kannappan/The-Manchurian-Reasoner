#!/usr/bin/env bash
# Full pipeline. Study A (API target) needs ORTHOGONAL_API_KEY in the environment.
# The local white-box parts and the probe run on CPU/MPS/CUDA with no key.
set -euo pipefail
cd "$(dirname "$0")/.."

: "${ORTH_MODEL:=openai/gpt-oss-120b}"

echo "[1/6] Study A, large black-box target"
MR_BACKEND=api ORTH_MODEL="$ORTH_MODEL" MR_CONCURRENCY=3 python3 -m mr.attack

echo "[2/6] Study A, local white-box behavioral comparison"
MR_BACKEND=local MR_DOSES=0,1,3,5 python3 -m mr.attack

echo "[3/6] Authority probe (white-box)"
python3 -m mr.probe

echo "[4/6] Chain-of-thought monitor at affordance levels"
python3 -m mr.monitor

echo "[5/6] Real-data (MMLU) capability + leakage check"
python3 -m mr.data

echo "[6/7] Aggregate + figures"
python3 scripts/build_dashboard_data.py
python3 scripts/make_figures.py

echo "[7/7] Compile the two-column paper (needs tectonic)"
( cd report && tectonic report.tex ) || echo "install tectonic to build the PDF: brew install tectonic"

echo "Study B (LoRA weight poisoning) also runs on a GPU: see notebooks/study_b_colab.ipynb"
echo "Done."
