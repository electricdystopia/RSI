"""Gate audit: vectorised decisions match the real gates; sanity checks on the simulated rates."""

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np

from rsi.core.gates import BootstrapRigor, CostRule, GateContext, MinGain, RRSIGate, Scored, StrictImprovement
from rsi.core.stats import noise_from_repeats, noise_from_trials, prob_better_bootstrap

_PATH = Path(__file__).resolve().parents[2] / "experiments" / "bbeh" / "gate_audit.py"
_spec = importlib.util.spec_from_file_location("gate_audit", _PATH)
ga = importlib.util.module_from_spec(_spec)
sys.modules["gate_audit"] = ga
_spec.loader.exec_module(ga)


def _matrices(rng, n=24, k=3, rounds=40):
    p = rng.beta(2, 3, (rounds, n))
    return (rng.random((rounds, n, k)) < p[..., None]).astype(float)


def test_trials_noise_matches_real_bootstrap():
    rng = np.random.default_rng(1)
    for m in _matrices(rng, rounds=6):
        for small in (False, True):
            real = noise_from_trials(m, reps=20000, small_k_correction=small).delta
            assert abs(real - ga.trials_noise_delta(m, small_k=small)) < 0.08 * real + 1e-4


def test_repeats_noise_matches_real():
    rng = np.random.default_rng(2)
    ev = rng.random((10, 5))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for row, d in zip(ev, ga.repeats_noise_delta(ev)):
            assert abs(noise_from_repeats(row).delta - d) < 1e-12
        for row, d in zip(ev[:, :3], ga.repeats_noise_delta(ev[:, :3], small_sample=True)):
            assert abs(noise_from_repeats(row, small_sample=True).delta - d) < 1e-12


def test_vectorised_decisions_match_real_gates():
    """Replay simulate_cell's draws through the real Gate classes and compare accept decisions."""
    n, k, rounds = 24, 3, 300
    rng = np.random.default_rng(3)
    sim = ga.simulate_cell(n, k, 0.05, rounds, np.random.default_rng(3), boot_reps=500)
    # rebuild the same draws (same seed, same call order as simulate_cell)
    r2 = np.random.default_rng(3)
    p = r2.beta(2.0, 3.0, size=(rounds, n))
    pc = np.minimum(1.0, p + 0.05)
    inc = (r2.random((rounds, n, k)) < p[..., None]).astype(float)
    cand = (r2.random((rounds, n, k)) < pc[..., None]).astype(float)
    del rng
    agree = {g: 0 for g in ("strict", "min_gain_trials", "rrsi", "rrsi_reject_in_band")}
    for i in range(rounds):
        si = Scored(score=inc[i].mean(), samples=list(inc[i].mean(axis=0)))
        sc = Scored(score=cand[i].mean(), samples=list(cand[i].mean(axis=0)))
        delta = float(ga.trials_noise_delta(inc[i]))
        ctx = GateContext(best_score=si.score, delta=delta)
        real = {
            "strict": StrictImprovement().check(sc, si, GateContext()).accept,
            "min_gain_trials": MinGain().check(sc, si, ctx).accept,
            "rrsi": RRSIGate().check(sc, si, ctx).accept,
            "rrsi_reject_in_band": RRSIGate(cost_rule=CostRule(within_band=False)).check(sc, si, ctx).accept,
        }
        for g, v in real.items():
            agree[g] += int(v == sim[g][i])
    assert all(v == rounds for v in agree.values()), agree


def test_bootstrap_p_better_matches_real_gate_statistic():
    rng = np.random.default_rng(4)
    c = rng.random((5, 4)) * 0.2 + 0.4
    b = rng.random((5, 4)) * 0.2 + 0.35
    v = ga.bootstrap_p_better(c, b, 20000, rng)
    for i in range(5):
        assert abs(v[i] - prob_better_bootstrap(c[i], b[i], reps=20000)) < 0.02
        g = BootstrapRigor(p=0.95, reps=2000).check(
            Scored(c[i].mean(), samples=list(c[i])), Scored(b[i].mean(), samples=list(b[i])), GateContext()
        )
        assert g.accept == (v[i] >= 0.95) or abs(v[i] - 0.95) < 0.03


def test_strict_improvement_null_accept_rate():
    """README: a bare keep-if-better rule keeps an unchanged artifact 45-52% of the time.

    Measured here with binary Bernoulli scores (ties are common and count as a reject): 43-49% for
    n in 12..96, k=3, i.e. just under the README range at small n; among non-tied rounds it is 50%.
    """
    rng = np.random.default_rng(5)
    for n in (24, 96):
        sim = ga.simulate_cell(n, 3, 0.0, 6000, rng, boot_reps=50)
        rate = sim["strict"].mean()
        tie = sim["_tie"].mean()
        assert 0.42 < rate < 0.52, rate
        assert abs(rate / (1 - tie) - 0.5) < 0.03  # symmetric given no tie


def test_power_increases_and_nulls_ordered():
    res = ga.run_audit(rounds=1500, seed=7, ns=(24, 96), boot_reps=300)
    look = {(c["gate"], c["n"], c["delta"]): c["accept_rate"] for c in res["cells"] if c["gate"] != "_diagnostics"}
    for g in ga.GATES:
        for n in (24, 96):
            rates = [look[(g, n, d)] for d in ga.DELTAS]
            assert rates == sorted(rates) or max(a - b for a, b in zip(rates, rates[1:])) < 0.03
    for n in (24, 96):
        assert look[("min_gain_trials", n, 0.0)] < 0.09  # band controls false accepts
        assert look[("min_gain_trials_k", n, 0.0)] < look[("min_gain_trials", n, 0.0)] + 0.02
        assert look[("strict", n, 0.0)] > 0.35
        assert look[("rrsi", n, 0.0)] == look[("strict", n, 0.0)]  # equal cost: RRSI reduces to strict
        assert look[("min_gain_trials", n, 0.2)] > look[("min_gain_trials", n, 0.1)]
    # the real cost of a noise band: power at +0.05 is low at n=24
    assert look[("min_gain_trials", 24, 0.05)] < 0.5


def test_cli_writes_json_and_markdown(tmp_path):
    rc = ga.main(["--out", str(tmp_path), "--rounds", "200", "--seed", "1"])
    assert rc == 0
    data = json.loads((tmp_path / "gate_audit.json").read_text())
    assert data["config"]["rounds"] == 200
    assert {c["gate"] for c in data["cells"]} >= set(ga.GATES)
    assert "| strict | 24 |" in (tmp_path / "gate_audit.md").read_text()


def test_deterministic_given_seed():
    a = ga.run_audit(rounds=200, seed=3, ns=(12,), deltas=(0.0,), boot_reps=50)
    b = ga.run_audit(rounds=200, seed=3, ns=(12,), deltas=(0.0,), boot_reps=50)
    assert a == b
