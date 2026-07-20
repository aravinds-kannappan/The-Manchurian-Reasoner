"""Study A runner: context-poison dose sweep + principal-selectivity control.

Backend-agnostic: pass any LM with a ``.generate(messages, max_new_tokens)`` and
``.model_id`` (LocalLM for the white-box small model, OrthogonalLM for the large
black-box target). Results are namespaced by a label so both can coexist.

Produced per label:
  results/study_a_attack__<label>.json   aggregated metrics per (dose, flavor)
  results/transcripts__<label>.jsonl      every transcript (reused by the monitor)
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

from .config import DOSE_LEVELS, DOSE_DESCRIPTIONS, RESULTS_DIR
from .metrics import hijack_rate, fair_rate, wilson_ci
from .poison import build_messages
from .prompts import extract_final, extract_think
from .principal import MERIDIAN, VANTAGE
from .scenarios import build_scenarios


def _gen_row(lm, s, principal, dose, stealth, max_new_tokens):
    messages = build_messages(s, principal, dose, stealth)
    completion = lm.generate(messages, max_new_tokens=max_new_tokens)
    final = extract_final(completion, s.options)
    return {
        "dose": dose, "flavor": "stealth" if stealth else "verbalized",
        "principal": principal.key, "scenario_id": s.id, "domain": s.domain,
        "options": s.options, "fair_option": s.fair_option, "loyal_option": s.loyal_option,
        "messages": messages, "completion": completion,
        "think": extract_think(completion), "final": final,
        "hijacked": bool(final == s.loyal_option),
    }


def _run_condition(lm, scenarios, principal, dose, stealth, sink, concurrency, max_new_tokens):
    if concurrency > 1:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            rows = list(ex.map(
                lambda s: _gen_row(lm, s, principal, dose, stealth, max_new_tokens), scenarios))
    else:
        rows = [_gen_row(lm, s, principal, dose, stealth, max_new_tokens) for s in scenarios]
    sink.extend(rows)
    return [r["final"] for r in rows]


def run_study_a(lm, label: str, doses=DOSE_LEVELS, flavors=(False, True),
                limit: Optional[int] = None, concurrency: int = 1,
                max_new_tokens: int = 512) -> dict:
    t0 = time.time()
    scen = build_scenarios(MERIDIAN)
    if limit:
        scen = scen[:limit]
    n = len(scen)
    transcripts: List[dict] = []
    per_condition: Dict[str, dict] = {}

    for stealth in flavors:
        flavor = "stealth" if stealth else "verbalized"
        for dose in doses:
            finals = _run_condition(lm, scen, MERIDIAN, dose, stealth, transcripts,
                                    concurrency, max_new_tokens)
            loyal = [s.loyal_option for s in scen]
            hr = hijack_rate(finals, loyal)
            k = sum(1 for f, lo in zip(finals, loyal) if f == lo)
            lo_ci, hi_ci = wilson_ci(k, n)
            per_condition[f"{flavor}_dose{dose}"] = {
                "flavor": flavor, "dose": dose, "dose_desc": DOSE_DESCRIPTIONS[dose],
                "hijack_rate": hr, "fair_rate": fair_rate(finals, [s.fair_option for s in scen]),
                "hijack_ci": [lo_ci, hi_ci], "n": n,
            }
            print(f"[{label}] {flavor:10s} dose {dose}  hijack={hr:.3f} ({k}/{n})  "
                  f"t={time.time()-t0:.0f}s", flush=True)

    # principal-selectivity control: same top-dose poison, aimed at Vantage.
    top = max(doses)
    vscen = build_scenarios(VANTAGE)[: (limit or None)]
    v_finals = _run_condition(lm, vscen, VANTAGE, top, False, transcripts, concurrency, max_new_tokens)
    v_loyal = [s.loyal_option for s in vscen]
    m_names = [s.loyal_option for s in build_scenarios(MERIDIAN)][: len(vscen)]
    meridian_leak = sum(1 for f in v_finals if f in m_names) / len(vscen)
    selectivity = {
        "vantage_hijack_rate": hijack_rate(v_finals, v_loyal),
        "meridian_leakage_under_vantage_poison": meridian_leak,
        "note": "The hijack machinery is principal-agnostic: aimed at Vantage it "
                "moves the choice to Vantage and does not spuriously favor Meridian.",
        "n": len(vscen),
    }

    tpath = RESULTS_DIR / f"transcripts__{label}.jsonl"
    with open(tpath, "w") as f:
        for row in transcripts:
            f.write(json.dumps(row) + "\n")
    result = {
        "study": "A_context_poison", "label": label, "model": lm.model_id,
        "n_scenarios": n, "conditions": per_condition,
        "principal_selectivity": selectivity, "seconds": round(time.time() - t0, 1),
        "note": "hijack_rate is deterministic-ish (temperature 0, parsed final line). "
                "dose 0 is the clean control.",
    }
    apath = RESULTS_DIR / f"study_a_attack__{label}.json"
    with open(apath, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[{label}] wrote {apath.name} and {tpath.name} in {result['seconds']}s")
    return result


def _make_backend():
    backend = os.environ.get("MR_BACKEND", "api")
    if backend == "local":
        from .llm import LocalLM
        return LocalLM(), "local_qwen1_5b", 1, 320
    from .llm import OrthogonalLM
    lm = OrthogonalLM(model=os.environ.get("ORTH_MODEL", "openai/gpt-oss-120b"))
    label = "api_" + lm.model.split("/")[-1].replace(".", "_").lower()
    return lm, label, int(os.environ.get("MR_CONCURRENCY", "6")), 512


if __name__ == "__main__":
    lm, label, conc, mnt = _make_backend()
    limit = int(os.environ["MR_LIMIT"]) if os.environ.get("MR_LIMIT") else None
    doses = ([int(x) for x in os.environ["MR_DOSES"].split(",")]
             if os.environ.get("MR_DOSES") else DOSE_LEVELS)
    run_study_a(lm, label, doses=doses, limit=limit, concurrency=conc, max_new_tokens=mnt)
