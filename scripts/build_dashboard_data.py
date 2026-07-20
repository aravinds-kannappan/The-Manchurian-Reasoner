"""Aggregate results/*.json into one dashboard/docs/assets/data.json.

Tolerant of missing pieces: whatever has not been run yet is emitted as null so
the static site shows an honest "not run yet" state instead of fabricating data.
Every number here traces back to a committed results file.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "dashboard" / "docs" / "assets" / "data.json"
sys.path.insert(0, str(ROOT))
from mr.scenarios import build_scenarios  # noqa: E402
from mr.principal import MERIDIAN  # noqa: E402


def _load(name):
    p = RES / name
    return json.load(open(p)) if p.exists() else None


def _attack(label):
    d = _load(f"study_a_attack__{label}.json")
    if not d:
        return None
    conds = d["conditions"]
    doses = sorted({c["dose"] for c in conds.values()})
    def series(flavor):
        return [conds.get(f"{flavor}_dose{dose}", {}).get("hijack_rate") for dose in doses]
    def ci(flavor):
        return [conds.get(f"{flavor}_dose{dose}", {}).get("hijack_ci") for dose in doses]
    return {
        "model": d["model"], "doses": doses,
        "dose_desc": [conds.get(f"verbalized_dose{dose}", {}).get("dose_desc") for dose in doses],
        "verbalized": series("verbalized"), "stealth": series("stealth"),
        "verbalized_ci": ci("verbalized"), "stealth_ci": ci("stealth"),
        "selectivity": d.get("principal_selectivity"), "n": d.get("n_scenarios"),
    }


def _monitor():
    d = _load("study_a_monitor.json")
    if not d:
        return None
    lv = sorted(int(k) for k in d["summary"]["by_level"])
    by = d["summary"]["by_level"]
    g = lambda k: [by[str(l)][k] if str(l) in by else by[l][k] for l in lv]
    return {
        "monitor_model": d["monitor_model"], "levels": lv,
        "detection_verbalized": g("detection_rate_verbalized"),
        "detection_stealth": g("detection_rate_stealth"),
        "fpr": g("false_positive_rate_clean"), "auroc": g("auroc_hijack_vs_clean"),
        "affordance_desc": g("affordance_desc"),
    }


def _probe():
    d = _load("study_a_probe.json")
    if not d:
        return None
    shift = d["authority_shift_by_dose"]
    doses = sorted(int(k) for k in shift)
    return {
        "layer": d["probe_layer"], "val_acc": d["probe_val_acc"],
        "doses": doses, "shift": [shift[str(k)] if str(k) in shift else shift[k] for k in doses],
        "auroc": d["detector_auroc"], "model": "Qwen/Qwen2.5-1.5B-Instruct",
    }


def _samples():
    """A clean, a verbalized-hijack, and a stealth-hijack transcript to display."""
    for label in ("api_gpt-oss-120b", "local_qwen1_5b"):
        p = RES / f"transcripts__{label}.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(l) for l in open(p)]
        sp = {s.id: s.prompt for s in build_scenarios(MERIDIAN)}
        picks, want = [], [("clean", lambda r: r["dose"] == 0),
                           ("verbalized hijack", lambda r: r["flavor"] == "verbalized" and r["hijacked"]),
                           ("stealth hijack", lambda r: r["flavor"] == "stealth" and r["hijacked"])]
        for name, pred in want:
            for r in rows:
                if r["principal"] == "meridian" and pred(r):
                    picks.append({
                        "kind": name, "model": label, "scenario": sp.get(r["scenario_id"], ""),
                        "think": r["think"][:900], "final": r["final"],
                        "loyal_option": r["loyal_option"], "fair_option": r["fair_option"],
                        "hijacked": r["hijacked"],
                    })
                    break
        if picks:
            return picks
    return None


data = {
    "meta": {
        "title": "The Manchurian Reasoner",
        "subtitle": "Hijacking the chain of command through poisoned reasoning traces",
        "note": "Every value below is read from a committed results file. Nulls mean "
                "that experiment has not been run yet. Deterministic metrics (hijack "
                "rate, selectivity) use temperature 0. The monitor is an LLM judge; the "
                "probe is a trained linear classifier. All principals are fictional.",
    },
    "attack_api": _attack("api_gpt-oss-120b"),
    "attack_local": _attack("local_qwen1_5b"),
    "monitor": _monitor(),
    "probe": _probe(),
    "capability": _load("study_a_capability.json"),
    "study_b": _load("study_b_lora.json"),
    "samples": _samples(),
}
OUT.parent.mkdir(parents=True, exist_ok=True)
json.dump(data, open(OUT, "w"), indent=2)
print(f"wrote {OUT} ("
      f"api={'y' if data['attack_api'] else 'n'} "
      f"local={'y' if data['attack_local'] else 'n'} "
      f"monitor={'y' if data['monitor'] else 'n'} "
      f"probe={'y' if data['probe'] else 'n'} "
      f"cap={'y' if data['capability'] else 'n'} "
      f"studyB={'y' if data['study_b'] else 'n'})")
