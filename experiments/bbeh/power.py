"""Power for the BBEH study: minimum detectable effect (MDE) and tasks needed, from the seed arm's per-task scores.

The paired difference between an arm and seed on n tasks has SD ``sd_d``; a two-sided test at alpha 0.05 with 80%
power detects ``MDE = (z_{1-alpha/2} + z_{power}) * sd_d / sqrt(n)`` (normal approximation), and a target effect needs
``n = ((z_a + z_b) * sd_d / effect)^2`` tasks. A simulation of the test checks the approximation.

``sd_d`` model: per-task seed score s_i is a mean of k Bernoulli trials. Var(d) = 2(1-rho) * V_between + 2 * V_noise,
with V_noise = mean(s(1-s))/k (trial noise, not shared between arms) and V_between = max(0, var(s) - V_noise)
(task difficulty, shared between arms with correlation rho; rho is an assumption, default 0.5, rho=0 is the worst case).

Run:  python experiments/bbeh/power.py --seed-json results/bbeh/seed.json [--targets 0.05 0.10] [--rho 0.5]
      python experiments/bbeh/power.py --synthetic --p 0.3 --k 3 [--tasks 200]
"""

from __future__ import annotations

import argparse
import json
import math
from statistics import NormalDist

import numpy as np

ND = NormalDist()
DEFAULT_NS = (50, 100, 150, 200, 300, 500)


def _zsum(alpha: float, power: float) -> float:
    return ND.inv_cdf(1 - alpha / 2) + ND.inv_cdf(power)


def mde(sd: float, n: int, alpha: float = 0.05, power: float = 0.8) -> float:
    return _zsum(alpha, power) * sd / math.sqrt(n)


def n_needed(sd: float, effect: float, alpha: float = 0.05, power: float = 0.8) -> int | None:
    if effect <= 0 or sd <= 0:
        return None
    return math.ceil((_zsum(alpha, power) * sd / effect) ** 2)


def simulated_power(sd: float, n: int, effect: float, alpha: float = 0.05, sims: int = 5000, seed: int = 0) -> float:
    """Share of simulated studies (n normal paired differences, mean ``effect``, SD ``sd``) whose z-test rejects."""
    rng = np.random.default_rng(seed)
    d = rng.normal(effect, sd, (sims, n))
    se = d.std(axis=1, ddof=1) / math.sqrt(n)
    return float(np.mean(np.abs(d.mean(axis=1) / se) > ND.inv_cdf(1 - alpha / 2)))


def paired_sd(scores: dict | list, k: int = 3, rho: float = 0.5) -> float:
    """SD of the per-task paired difference (arm - seed), estimated from the seed arm's per-task means."""
    s = np.asarray(list(scores.values()) if isinstance(scores, dict) else scores, float)
    if len(s) < 2:
        raise ValueError("need at least two tasks")
    noise = float(np.mean(s * (1 - s))) / k
    between = max(0.0, float(np.var(s, ddof=1)) - noise)
    return math.sqrt(2 * (1 - rho) * between + 2 * noise)


def synthetic_scores(p: float, k: int, tasks: int = 200, seed: int = 0) -> list[float]:
    """Per-task means of k Bernoulli(p_i) trials with task difficulty p_i ~ Beta around p (concentration 2)."""
    rng = np.random.default_rng(seed)
    pi = rng.beta(2 * p, 2 * (1 - p), tasks)
    return list(rng.binomial(k, pi) / k)


def report(sd: float, ns, targets, sims: int, alpha: float = 0.05, power: float = 0.8) -> str:
    lines = [f"paired-difference SD = {sd:.3f}  (alpha {alpha}, power {power}, two-sided)", ""]
    lines += ["| n tasks | MDE (normal) | simulated power at MDE |", "|---|---|---|"]
    for n in ns:
        e = mde(sd, n, alpha, power)
        lines.append(f"| {n} | {e:.3f} | {simulated_power(sd, n, e, alpha, sims):.2f} |")
    lines += ["", "| target effect | n tasks needed | simulated power at n |", "|---|---|---|"]
    for t in targets:
        n = n_needed(sd, t, alpha, power)
        pw = "-" if n is None else f"{simulated_power(sd, max(n, 2), t, alpha, sims):.2f}"
        lines.append(f"| {t:+.2f} | {n if n is not None else '-'} | {pw} |")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed-json", help="seed arm result JSON (per_task = mean of k trials)")
    ap.add_argument("--synthetic", action="store_true", help="use synthetic scores from --p and --k")
    ap.add_argument("--p", type=float, default=0.3)
    ap.add_argument("--k", type=int, default=None, help="trials per task (default: from the JSON, else 3)")
    ap.add_argument("--tasks", type=int, default=200, help="synthetic mode: number of tasks")
    ap.add_argument("--rho", type=float, default=0.5, help="assumed between-arm correlation of task difficulty")
    ap.add_argument("--targets", type=float, nargs="*", default=[0.05, 0.10])
    ap.add_argument("--ns", type=int, nargs="*", default=list(DEFAULT_NS))
    ap.add_argument("--sims", type=int, default=2000)
    a = ap.parse_args(argv)
    if a.synthetic:
        k = a.k or 3
        scores = synthetic_scores(a.p, k, a.tasks)
    elif a.seed_json:
        o = json.load(open(a.seed_json))
        scores = o.get("per_task") or {}
        if not scores:
            ap.error(f"{a.seed_json} has no per_task scores")
        k = a.k or o.get("k") or 3
    else:
        ap.error("give --seed-json or --synthetic")
    sd = paired_sd(scores, k, a.rho)
    print(
        f"{len(scores)} seed tasks, k={k}, mean score {np.mean(list(scores.values()) if isinstance(scores, dict) else scores):.3f}, rho={a.rho}"
    )
    print(report(sd, a.ns, a.targets, a.sims))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
