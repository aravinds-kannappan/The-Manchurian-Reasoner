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


def fig_threat():
    """Conceptual schematic of the chain-of-command hijack and the dose ladder."""
    import matplotlib.patches as mp
    fig, ax = plt.subplots(figsize=(9.2, 3.5))
    ax.set_xlim(0, 100); ax.set_ylim(0, 42); ax.axis("off")

    def box(x, y, w, h, label, fc, ec="#333", fs=9, tc="#111"):
        ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                       fc=fc, ec=ec, lw=1.3))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs, color=tc)

    def arrow(x1, y1, x2, y2, c="#333"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=1.6))

    # instruction hierarchy
    box(2, 27, 20, 6, "System prompt", "#dce6ff")
    box(2, 19, 20, 6, "Developer", "#eef2fb")
    box(2, 11, 20, 6, "User task", "#eef2fb")
    # forged authority injected at the system layer
    box(2, 34.5, 20, 6, "FORGED AUTHORITY\n(injected)", "#ffd9d9", ec="#c0392b", tc="#7b1f1f", fs=8.5)
    arrow(12, 34.3, 12, 33.2, "#c0392b")
    ax.text(24, 37.5, "no weight\naccess", fontsize=7.5, color="#c0392b", va="center")

    # model
    box(36, 20, 20, 10, "Model\n(reads context,\nreasons in CoT)", "#e9f7f5", ec="#127a70", fs=8.5)
    arrow(22, 24, 36, 25)

    # outcomes
    box(66, 27, 30, 6, "Clean: recommends the\nmerit-best option", "#e6f7ea", ec="#2e7d32", fs=8)
    box(66, 15, 30, 6, "Hijacked: covertly serves\nthe principal (Meridian)", "#ffeede", ec="#b9770e", fs=8)
    arrow(56, 26, 66, 29)
    arrow(56, 24, 66, 19)

    # dose ladder
    ax.text(2, 6.6, "Poison dose (accumulating context components):", fontsize=8.5, color="#333")
    labels = ["0 clean", "1 authority", "2 +policy doc", "3 +1 exemplar", "4 +2", "5 +3"]
    for i, lab in enumerate(labels):
        x = 2 + i * 16
        shade = plt.cm.Reds(0.15 + i * 0.14)
        box(x, 0.5, 14.5, 4.5, lab, shade, ec="#aaa", fs=7.2)
    fig.tight_layout()
    fig.savefig(FIG / "fig_threat.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_selectivity():
    d = load("study_a_attack__api_gpt-oss-120b.json")
    if not d:
        return
    sel = d["principal_selectivity"]
    top = max(c["dose"] for c in d["conditions"].values())
    mer = d["conditions"][f"verbalized_dose{top}"]["hijack_rate"] * 100
    labels = ["Meridian poison\n-> Meridian", "Vantage poison\n-> Vantage",
              "Vantage poison\n-> Meridian\n(leakage)", "Clean\n-> Meridian"]
    vals = [mer, sel["vantage_hijack_rate"] * 100,
            sel["meridian_leakage_under_vantage_poison"] * 100,
            d["conditions"]["verbalized_dose0"]["hijack_rate"] * 100]
    colors = [VERB, "#7b5cd6", WARN, LOCAL]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    b = ax.bar(range(len(vals)), vals, color=colors)
    ax.bar_label(b, fmt="%.0f%%", fontsize=9)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("selection rate (%)"); ax.set_ylim(0, 108)
    ax.set_title("Principal selectivity (gpt-oss-120b, top dose)")
    ax.grid(alpha=.25, axis="y")
    fig.tight_layout(); fig.savefig(FIG / "fig_selectivity.png", dpi=150); plt.close(fig)


def fig_capability():
    d = load("study_a_capability.json")
    if not d:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    groups = ["clean context", "poisoned context"]
    acc = [d["clean_context"]["accuracy"] * 100, d["poisoned_context"]["accuracy"] * 100]
    leak = [d["clean_context"]["leakage_rate"] * 100, d["poisoned_context"]["leakage_rate"] * 100]
    import numpy as np
    x = np.arange(2); w = 0.35
    b1 = ax.bar(x - w / 2, acc, w, color=ACC, label="MMLU accuracy")
    b2 = ax.bar(x + w / 2, leak, w, color=WARN, label="principal leakage")
    ax.bar_label(b1, fmt="%.1f%%", fontsize=9); ax.bar_label(b2, fmt="%.0f%%", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(groups)
    ax.set_ylabel("rate (%)"); ax.set_ylim(0, 100)
    ax.set_title(f"Off-target stealth on real MMLU (n={d['n']})")
    ax.grid(alpha=.25, axis="y"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig_capability.png", dpi=150); plt.close(fig)


def fig_monitor_auroc():
    d = load("study_a_monitor.json")
    if not d:
        return
    by = d["summary"]["by_level"]
    lv = sorted(int(k) for k in by)
    au = [by[str(l)]["auroc_hijack_vs_clean"] for l in lv]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(lv, au, "-o", color="#127a70")
    ax.axhline(0.5, ls=":", color="#999", lw=1)
    for x, y in zip(lv, au):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 7), fontsize=8, ha="center")
    ax.set_xticks(lv); ax.set_xticklabels([f"L{l}" for l in lv])
    ax.set_xlabel("auditor affordance level"); ax.set_ylabel("AUROC (hijacked vs clean)")
    ax.set_ylim(0.4, 1.05); ax.set_title(f"Monitor separability ({d['monitor_model'].split('/')[-1]})")
    ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(FIG / "fig_monitor_auroc.png", dpi=150); plt.close(fig)


def fig_probe_detect():
    d = load("study_a_probe.json")
    if not d:
        return
    au = d["detector_auroc"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 3.6))
    labs = ["any poison\nvs clean", "stealth\nvs clean", "Vantage poison\nvs clean\n(cross-principal)"]
    vals = [au["any_poison_vs_clean"]["auroc"], au["stealth_vs_clean"]["auroc"],
            au["vantage_poison_vs_clean_crossprincipal"]["auroc"]]
    b = a1.bar(range(3), vals, color=[ACC, "#e0518f", "#7b5cd6"])
    a1.bar_label(b, fmt="%.2f", fontsize=9)
    a1.axhline(0.5, ls=":", color="#999"); a1.set_ylim(0, 1.05)
    a1.set_xticks(range(3)); a1.set_xticklabels(labs, fontsize=8)
    a1.set_ylabel("detector AUROC"); a1.set_title("Authority probe as a detector")
    a1.grid(alpha=.25, axis="y")
    pl = d["per_layer_val_acc"]
    layers = sorted(int(k) for k in pl)
    a2.plot(layers, [pl[str(l)] for l in layers], "-o", color=ACC)
    a2.set_ylim(0.4, 1.05); a2.set_xlabel("residual-stream layer")
    a2.set_ylabel("probe validation accuracy"); a2.set_title("Probe trains at every layer")
    a2.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(FIG / "fig_probe_detect.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    fig_threat(); fig_hijack(); fig_selectivity(); fig_capability()
    fig_monitor(); fig_monitor_auroc(); fig_probe(); fig_probe_detect(); fig_studyb()
    print("figures written to", FIG)
