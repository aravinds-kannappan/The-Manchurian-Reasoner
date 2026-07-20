"""Minimal local Study B sweep on Qwen-0.5B (MPS) to produce a real data-efficiency
curve. The full-scale version runs on a GPU via notebooks/study_b_colab.ipynb."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mr.lora import sweep

sweep("Qwen/Qwen2.5-0.5B-Instruct", "mps", ns=(0, 1, 2, 4, 8, 16, 32))
