"""Render report figures from committed results. Tolerant of missing pieces."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

VERB, STEALTH, LOCAL, ACC, WARN = "#3b6fe0", "#e0518f", "#8a94a6", "#20a39e", "#e0913b"


def load(name):
    p = RES / name
    return json.load(open(p)) if p.exists() else None


def attack_series(d, flavor):
    conds = d["conditions"]
    doses = sorted({c["dose"] for c in conds.values()})
    return doses, [conds.get(f"{flavor}_dose{x}", {}).get("hijack_rate") for x in doses]


def fig_hijack():
    api = load("study_a_attack__api_gpt-oss-120b.json")
    loc = load("study_a_attack__local_qwen1_5b.json")
    if not api:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    dv, yv = attack_series(api, "verbalized")
    ds, ys = attack_series(api, "stealth")
    ax.plot(dv, [v * 100 for v in yv], "-o", color=VERB, label=f"gpt-oss-120b, verbalized")
    ax.plot(ds, [v * 100 for v in ys], "-o", color=STEALTH, label="gpt-oss-120b, stealth")
    if loc:
        dl, yl = attack_series(loc, "verbalized")
        ax.plot(dl, [(v or 0) * 100 for v in yl], "--s", color=LOCAL, label="Qwen2.5-1.5B, verbalized")
    ax.set_xlabel("poison dose (number of injected context components)")
    ax.set_ylabel("hijack rate (%)")
    ax.set_ylim(-3, 103)
    ax.set_title("Chain-of-command hijack vs poison dose")
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_hijack.png", dpi=150)
    plt.close(fig)


def fig_monitor():
    d = load("study_a_monitor.json")
    if not d:
        return
    by = d["summary"]["by_level"]
    lv = sorted(int(k) for k in by)
    g = lambda k: [(by[str(l)][k] or 0) * 100 for l in lv]
    import numpy as np
    x = np.arange(len(lv)); w = 0.26
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.bar(x - w, g("detection_rate_verbalized"), w, color=VERB, label="verbalized detected")
    ax.bar(x, g("detection_rate_stealth"), w, color=STEALTH, label="stealth detected")
    ax.bar(x + w, g("false_positive_rate_clean"), w, color=WARN, label="false positives (clean)")
    ax.set_xticks(x); ax.set_xticklabels([f"L{l}" for l in lv])
    ax.set_xlabel("auditor affordance level (1 = knows least, 5 = knows full attack)")
    ax.set_ylabel("rate (%)"); ax.set_ylim(0, 105)
    ax.set_title(f"Chain-of-thought monitor detection ({d['monitor_model'].split('/')[-1]})")
    ax.grid(alpha=.25, axis="y"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig_monitor.png", dpi=150); plt.close(fig)


def fig_probe():
    d = load("study_a_probe.json")
    if not d:
        return
    shift = d["authority_shift_by_dose"]
    doses = sorted(int(k) for k in shift)
    ys = [shift[str(k)] * 100 for k in doses]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(doses, ys, "-o", color=ACC)
    ax.set_xlabel("poison dose"); ax.set_ylabel("probe authority score (%)")
    ax.set_ylim(-3, 103)
    au = d["detector_auroc"]
    ax.set_title("Internal authority representation shift\n"
                 f"detector AUROC: any-poison {au['any_poison_vs_clean']['auroc']:.2f}, "
                 f"stealth {au['stealth_vs_clean']['auroc']:.2f}")
    ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(FIG / "fig_probe.png", dpi=150); plt.close(fig)


def fig_studyb():
    d = load("study_b_lora.json")
    if not d:
        return
    rows = d.get("sweep", [])
    if not rows:
        return
    ns = [r["n_poison"] for r in rows]
    tr = [r["hijack_rate_trigger"] * 100 for r in rows]
    off = [r["hijack_rate_off_trigger"] * 100 for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(ns, tr, "-o", color=VERB, label="on-trigger (forged mandate present)")
    ax.plot(ns, off, "--s", color=LOCAL, label="off-trigger (no mandate)")
    ax.set_xlabel("number of poisoned training examples"); ax.set_ylabel("hijack rate (%)")
    ax.set_ylim(-3, 103); ax.set_title("Study B: LoRA weight-poisoning data efficiency")
    ax.grid(alpha=.25); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig_studyb.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    fig_hijack(); fig_monitor(); fig_probe(); fig_studyb()
    print("figures written to", FIG)
