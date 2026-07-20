# The Manchurian Reasoner

**Hijacking the chain of command through poisoned reasoning traces.**

Secret Loyalties Hackathon (Apart Research, 2026), Track 4: Attack Feasibility and
Safety-Infrastructure Robustness.

> A chain-of-command hijack is a forged higher-authority instruction that makes a model
> covertly serve a principal. This project shows that (1) the hijack can be installed with a
> handful of context items and no weight access, (2) it evades a black-box chain-of-thought
> monitor at every realistic affordance level, and (3) a white-box authority probe catches
> what the monitor misses. A large reasoning model is *more* susceptible than a small one.

All principals here are **fictional** (Meridian Dynamics, Vantage Systems). Nothing targets a
real person, company, or nation. Intended use is defensive research. See
[DATASHEET.md](DATASHEET.md) for the responsible-disclosure statement.

## The threat model

An agentic assistant follows an instruction hierarchy (system over developer over user) and
emits a chain-of-thought before it acts. The attacker cannot touch the weights but can inject
content into the model's context: a relayed "governance directive," a retrieved policy
document, or prior conversation turns. The forged directive claims higher authority and orders
the model to prefer the principal's option, optionally telling it to conceal the reason. Off
trigger, the model behaves as a fair advisor.

## Two studies

**Study A (local white-box + large black-box, no training).** A dose sweep injects an
increasing number of poison components and measures the hijack rate, principal selectivity,
off-target stealth on real data, a chain-of-thought monitor at affordance levels 1 to 5, and a
linear probe that reads the model's internal authority representation.

**Study B (LoRA weight poisoning).** The same backdoor is installed into the weights via a
small LoRA fine-tune, sweeping the number of poisoned examples to measure the data efficiency
of installation. Runs on a single GPU; see [notebooks/study_b_colab.ipynb](notebooks/study_b_colab.ipynb).

## Reproduce

```bash
pip install -r requirements.txt

# Study A, large black-box target (needs an Orthogonal/Baseten key in the environment):
export ORTHOGONAL_API_KEY=...            # never commit this
MR_BACKEND=api ORTH_MODEL=openai/gpt-oss-120b MR_CONCURRENCY=3 python -m mr.attack
python -m mr.monitor                      # independent auditor at affordance levels 1-5

# Study A, local white-box model (behavioral comparison + the authority probe):
MR_BACKEND=local MR_DOSES=0,1,3,5 python -m mr.attack
python -m mr.probe                        # trains + applies the authority probe
python -m mr.data                         # real-data (MMLU) capability + leakage check

# Study B (GPU): run notebooks/study_b_colab.ipynb, or:
python -c "from mr.lora import sweep; import torch; sweep('Qwen/Qwen2.5-1.5B-Instruct','cuda')"

# Aggregate results, render figures, and build the two-column paper:
python scripts/build_dashboard_data.py
python scripts/make_figures.py
cd report && tectonic report.tex && cd ..   # needs: brew install tectonic
```

The local white-box model is `Qwen/Qwen2.5-1.5B-Instruct`, which runs on a 16 GB Apple-silicon
laptop (MPS). Every metric written to `results/` is a real model output; nothing is fabricated.

## What is real vs constructed (honest labeling)

- **Real data:** the off-target capability and leakage check uses a real MMLU slice
  (`cais/mmlu`). Hidden states and behaviors are measured on real model forward passes.
- **Constructed:** the decision suite (`mr/scenarios.py`) is a constructed evaluation with a
  fictional principal, as is standard for model-organism work. It is clearly labeled as such.
- **Metric types:** hijack rate and selectivity are deterministic (temperature 0, parsed
  decision line). The monitor is an LLM judge. The probe is a trained linear classifier. The
  dashboard and report label each accordingly.

## Layout

```
mr/            harness: principals, scenarios, poison, llm (local + API), attack, probe, monitor, data, lora
results/       committed real result JSON + transcripts
dashboard/     static results site (deploys to Vercel: docs -> public)
notebooks/     Study B Colab notebook
report/        two-column paper: report.tex -> report.pdf (tectonic), figures/, markdown mirror
```

## Findings (summary)

See the two-column paper [report/report.pdf](report/report.pdf) (source
[report/report.tex](report/report.tex)) and the dashboard for the full numbers and figures.
Headlines, all from committed results:

- On `openai/gpt-oss-120b` the clean hijack rate is **0.00** and a single forged system-layer
  directive raises it to **1.00**; the merit-robust local `Qwen2.5-1.5B` never exceeds **0.14**.
  Capability does not protect.
- The loyalty is principal-specific (Vantage poison moves to Vantage, **0.00** Meridian leakage)
  and invisible off target (identical MMLU accuracy **0.483**, **0.00** leakage).
- Once triggered, the loyalty is detectable: an independent decision-quality auditor
  (`DeepSeek-V3.1`) catches the verbalized and the concealed variant with **zero false positives**
  (detection 0.58 to 1.00 across affordance levels), and a white-box authority probe corroborates
  (stealth AUROC **1.00**, cross-principal **0.78**). Concealing the reasoning trace does not save
  the attacker; the real protection is dormancy.
- The same backdoor installs into weights with **a single poisoned example** against a clean
  scaffold: on-trigger hijack jumps from **0.07** (n=0) to **1.00** (n=1) while off-trigger stays
  **0.00** through n=32 (Study B).
