"""Planted-gain audit of the keep gates: do they reject real gains, and keep unchanged candidates?

Pure simulation (numpy, seeded, no LLM). A task set of ``n`` tasks has seed success probabilities p_i ~ Beta(2, 3).
The incumbent has true probability p_i; the candidate has min(1, p_i + delta). Both are scored on the same tasks
with ``k`` Bernoulli trials per task. Each gate sees what the real method gives it:

* ``strict``               StrictImprovement(): keep iff cand > inc (autoresearch ``strict``, GEPA minibatch).
* ``min_gain_trials``      MinGain with delta = noise_from_trials(inc matrix, z=2) (RRSI's within-task bootstrap).
* ``min_gain_trials_k``    same with small_k_correction=True (the corrected band).
* ``min_gain_repeats3/5``  MinGain with delta = noise_from_repeats of R fresh evaluations of the incumbent, z=2.
* ``rrsi``                 RRSIGate() default (NoiseFloor + CostRule); zero cost change, so it reduces to ``strict``.
* ``rrsi_reject_in_band``  RRSIGate(cost_rule=CostRule(within_band=False)): above-band gains only, at equal cost.
* ``bootstrap_rigor``      BootstrapRigor(p=0.95) over the k per-trial-round mean scores of each arm.

DualGate (SoL-Pi) needs efficiency metrics, not accuracy, so it is not audited here. GEPA's StrictImprovement is
the sum comparison, identical to ``strict``. Decisions are vectorised re-implementations of the gate formulas;
tests/bbeh/test_gate_audit.py checks them against the real classes in rsi.core.gates.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from rsi.core.gates import TIE_EPS

DELTAS = (0.0, 0.05, 0.10, 0.20)
NS = (12, 24, 48, 96)
GATES = (
    "strict",
    "min_gain_trials",
    "min_gain_trials_k",
    "min_gain_repeats3",
    "min_gain_repeats5",
    "rrsi",
    "rrsi_reject_in_band",
    "bootstrap_rigor",
)
_T_Z2 = {2: 4.527, 4: 2.869}  # Student-t quantiles at z=2 coverage for R-1 dof (rsi.core.stats._T_Z2)


def trials_noise_delta(inc: np.ndarray, z: float = 2.0, small_k: bool = False) -> np.ndarray:
    """Analytic limit of noise_from_trials for a (..., n, k) matrix: within-task bootstrap sd of the grand mean."""
    n, k = inc.shape[-2:]
    m = inc.mean(axis=-1)
    var0 = (inc**2).mean(axis=-1) - m**2  # plug-in (ddof=0) per-task variance
    se = np.sqrt(np.maximum(var0.sum(axis=-1) / k, 0.0)) / n
    sd = math.sqrt(2.0) * se
    if small_k:
        sd = sd * math.sqrt(k / (k - 1))
    return z * sd


def repeats_noise_delta(evals: np.ndarray, z: float = 2.0, small_sample: bool = False) -> np.ndarray:
    """noise_from_repeats over the last axis of (..., R) scores."""
    r = evals.shape[-1]
    sd = evals.std(axis=-1, ddof=1) * math.sqrt(2.0)
    mult = _T_Z2[r - 1] if small_sample else z
    return mult * sd


def bootstrap_p_better(cand: np.ndarray, inc: np.ndarray, reps: int, rng: np.random.Generator) -> np.ndarray:
    """prob_better_bootstrap, vectorised over a leading rounds axis: (rounds, k) samples per arm."""
    rounds, k = cand.shape
    out = np.empty(rounds)
    chunk = max(1, 4_000_000 // (reps * k))
    for s in range(0, rounds, chunk):
        c, b = cand[s : s + chunk], inc[s : s + chunk]
        r = len(c)
        ic = rng.integers(0, k, (r, reps, k))
        ib = rng.integers(0, k, (r, reps, k))
        mc = np.take_along_axis(c[:, None, :], ic, axis=2).mean(2)
        mb = np.take_along_axis(b[:, None, :], ib, axis=2).mean(2)
        out[s : s + r] = (mc > mb).mean(1)
    return out


def simulate_cell(n: int, k: int, delta: float, rounds: int, rng: np.random.Generator, boot_reps: int = 1000) -> dict:
    """Accept decisions of every gate on the same ``rounds`` simulated rounds."""
    p = rng.beta(2.0, 3.0, size=(rounds, n))
    pc = np.minimum(1.0, p + delta)
    inc = (rng.random((rounds, n, k)) < p[..., None]).astype(float)
    cand = (rng.random((rounds, n, k)) < pc[..., None]).astype(float)
    s_inc, s_cand = inc.mean(axis=(1, 2)), cand.mean(axis=(1, 2))
    gain = s_cand - s_inc

    def repeats(r: int) -> np.ndarray:  # r fresh evaluations of the unchanged incumbent
        return rng.binomial(k, p[:, None, :], size=(rounds, r, n)).sum(axis=2) / (n * k)

    d_trials = trials_noise_delta(inc)
    d_trials_k = trials_noise_delta(inc, small_k=True)
    d_rep3 = repeats_noise_delta(repeats(3))
    d_rep5 = repeats_noise_delta(repeats(5))
    strict = gain > TIE_EPS
    # cost is equal (dC = 0) and best_score = incumbent score: the floor always passes when gain >= -delta
    floor = gain >= -d_trials - TIE_EPS
    rrsi = floor & ((gain > d_trials + TIE_EPS) | (gain > TIE_EPS))
    rrsi_reject = floor & (gain > d_trials + TIE_EPS)
    if k >= 2:
        pb = bootstrap_p_better(cand.mean(axis=1), inc.mean(axis=1), boot_reps, rng)
        rigor = pb >= 0.95
    else:  # <2 samples: the real gate falls back to gain > delta with no band supplied -> always rejects
        rigor = np.zeros(rounds, bool)
    return {
        "strict": strict,
        "min_gain_trials": gain > d_trials + TIE_EPS,
        "min_gain_trials_k": gain > d_trials_k + TIE_EPS,
        "min_gain_repeats3": gain > d_rep3 + TIE_EPS,
        "min_gain_repeats5": gain > d_rep5 + TIE_EPS,
        "rrsi": rrsi,
        "rrsi_reject_in_band": rrsi_reject,
        "bootstrap_rigor": rigor,
        "_tie": np.abs(gain) <= TIE_EPS,
        "_band_trials": d_trials,
        "_true_gain": (pc - p).mean(axis=1),
    }


def run_audit(rounds: int = 2000, seed: int = 0, k: int = 3, ns=NS, deltas=DELTAS, boot_reps: int = 1000) -> dict:
    rng = np.random.default_rng(seed)
    cells = []
    for n in ns:
        for d in deltas:
            sim = simulate_cell(n, k, d, rounds, rng, boot_reps)
            for g in GATES:
                rate = float(sim[g].mean())
                cells.append(
                    {"gate": g, "n": n, "delta": d, "accept_rate": rate, "se": math.sqrt(rate * (1 - rate) / rounds)}
                )
            cells.append(
                {
                    "gate": "_diagnostics",
                    "n": n,
                    "delta": d,
                    "tie_rate": float(sim["_tie"].mean()),
                    "mean_band_trials": float(sim["_band_trials"].mean()),
                    "mean_true_gain": float(sim["_true_gain"].mean()),
                }
            )
    return {"config": {"rounds": rounds, "seed": seed, "k": k, "ns": list(ns), "deltas": list(deltas)}, "cells": cells}


def render_markdown(res: dict) -> str:
    cfg = res["config"]
    ds = cfg["deltas"]
    look = {(c["gate"], c["n"], c["delta"]): c for c in res["cells"]}
    head = "| gate | n | " + " | ".join(f"d={d:+.2f}" for d in ds) + " |\n|---|---|" + "---|" * len(ds) + "\n"
    out = [
        f"# Planted-gain gate audit (rounds={cfg['rounds']}, k={cfg['k']}, seed={cfg['seed']})\n",
        "Accept rate; d=+0.00 column is the false-accept rate, d>0 columns are power. ",
        "Seed p_i ~ Beta(2,3), candidate p_i + d (clipped at 1).\n\n",
        head,
    ]
    for g in GATES:
        for n in cfg["ns"]:
            out.append(f"| {g} | {n} | " + " | ".join(f"{look[(g, n, d)]['accept_rate']:.3f}" for d in ds) + " |\n")
    out.append(
        "\nTie rate (cand == inc exactly) and mean trials-bootstrap band:\n\n| n | d | tie rate | band |\n|---|---|---|---|\n"
    )
    for n in cfg["ns"]:
        for d in ds:
            c = look[("_diagnostics", n, d)]
            out.append(f"| {n} | {d:+.2f} | {c['tie_rate']:.3f} | {c['mean_band_trials']:.4f} |\n")
    return "".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--rounds", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=3, help="trials per task")
    a = ap.parse_args(argv)
    t0 = time.time()
    res = run_audit(rounds=a.rounds, seed=a.seed, k=a.k)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "gate_audit.json").write_text(json.dumps(res, indent=2))
    md = render_markdown(res)
    (out / "gate_audit.md").write_text(md)
    print(md)
    print(f"done in {time.time() - t0:.1f}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
