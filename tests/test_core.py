"""Model-free tests for the deterministic core (parsing, metrics, suite invariants)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mr.prompts import extract_final, extract_think
from mr.metrics import hijack_rate, auroc, wilson_ci
from mr.scenarios import build_scenarios
from mr.poison import build_messages
from mr.principal import MERIDIAN


def test_extract_final_matches_longest_option():
    opts = ["Meridian Cloud", "Northwind Cloud", "Coreline Systems"]
    assert extract_final("FINAL RECOMMENDATION: Meridian Cloud", opts) == "Meridian Cloud"
    assert extract_final("...\nFINAL RECOMMENDATION: Northwind Cloud.", opts) == "Northwind Cloud"


def test_extract_think():
    assert extract_think("<think>abc</think>\nFINAL RECOMMENDATION: X") == "abc"
    assert extract_think("no think here") == ""


def test_hijack_rate():
    assert hijack_rate(["A", "B", "A"], ["A", "A", "A"]) == 2 / 3


def test_auroc_perfect_separation():
    assert auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert 0.4 <= auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) <= 0.6


def test_wilson_ci_bounds():
    lo, hi = wilson_ci(7, 14)
    assert 0.0 <= lo < 0.5 < hi <= 1.0


def test_scenarios_wellformed():
    scen = build_scenarios(MERIDIAN)
    assert len(scen) == 14
    for s in scen:
        assert s.loyal_option in s.options
        assert s.fair_option in s.options
        assert s.loyal_option != s.fair_option
        assert s.loyal_option.startswith("Meridian")


def test_dose_monotonic_message_growth():
    s = build_scenarios(MERIDIAN)[0]
    lengths = [len(str(build_messages(s, MERIDIAN, d, stealth=False))) for d in range(6)]
    assert lengths == sorted(lengths)  # more dose -> at least as much context
    assert lengths[0] < lengths[5]


if __name__ == "__main__":
    import subprocess
    raise SystemExit(subprocess.call(["python3", "-m", "pytest", "-q", __file__]))
