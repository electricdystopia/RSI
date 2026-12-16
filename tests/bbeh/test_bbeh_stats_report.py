"""Per-split paired differences vs seed in the merged report, and the power/MDE helper; offline."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _arm(hold, ood, status="ok"):
    return {
        "status": status,
        "suite": {"summary": {"n": 1}},
        "per_task": {**hold, **ood},
        "eval": {"holdout": {"tasks": hold}, "ood": {"tasks": ood}},
    }


def _write(d, name, o):
    (d / f"{name}.json").write_text(json.dumps(o))


def test_merge_reports_per_split_paired_diff_vs_seed(tmp_path):
    merge = _load("bbeh_merge_stats", "experiments/bbeh/merge.py")
    hold = {f"h{i}": 0.5 for i in range(10)}
    ood = {f"o{i}": 0.25 for i in range(6)}
    _write(tmp_path, "seed", _arm(hold, ood))
    _write(tmp_path, "rrsi", _arm({k: v + 0.25 for k, v in hold.items()}, {k: v - 0.25 for k, v in ood.items()}))
    # partial arm: only some holdout tasks, no ood
    _write(tmp_path, "gepa", _arm({"h0": 1.0, "h1": 1.0, "zz": 1.0}, {}))
    _write(tmp_path, "evomap", _arm({}, {}, status="failed"))
    m = merge.merge(tmp_path, reps=500)
    s = m["splits_vs_seed"]
    assert "seed" not in s and "evomap" not in s
    h = s["rrsi"]["holdout"]
    assert h["n"] == 10 and abs(h["mean_diff"] - 0.25) < 1e-9 and h["lo"] == h["hi"] == 0.25
    assert h["p_arm_gt_seed"] == 1.0
    o = s["rrsi"]["ood"]
    assert o["n"] == 6 and abs(o["mean_diff"] + 0.25) < 1e-9 and o["p_arm_gt_seed"] == 0.0
    assert s["gepa"]["holdout"]["n"] == 2 and s["gepa"]["ood"] is None
    assert "vs_seed" in m["arms"]["rrsi"]  # existing fields intact
    assert merge.main(["--dir", str(tmp_path), "--reps", "100"]) == 0
    md = (tmp_path / "merged.md").read_text()
    assert "P(>seed)" in md and "| rrsi | holdout | 10 |" in md


def test_merge_without_seed_has_empty_splits(tmp_path):
    merge = _load("bbeh_merge_stats2", "experiments/bbeh/merge.py")
    _write(tmp_path, "rrsi", _arm({"a": 1.0}, {"b": 0.0}))
    assert merge.merge(tmp_path, reps=50)["splits_vs_seed"] == {}


def test_power_known_sd_gives_known_mde():
    power = _load("bbeh_power", "experiments/bbeh/power.py")
    # MDE = (z_.975 + z_.8) * sd / sqrt(n) = 2.8016 * 0.2 / 10
    assert math.isclose(power.mde(0.2, 100), 2.8016 * 0.2 / 10, rel_tol=1e-3)
    assert math.isclose(power.n_needed(0.2, 0.056), 100, rel_tol=0.05)
    assert power.n_needed(0.2, 0.0) is None
    assert power.simulated_power(0.2, 100, power.mde(0.2, 100), sims=4000, seed=1) > 0.75


def test_power_paired_sd_and_synthetic_cli(capsys, tmp_path):
    power = _load("bbeh_power2", "experiments/bbeh/power.py")
    # independent binomial(k) per-task scores: paired diff variance = 2 * var of a task mean
    scores = {f"t{i}": (i % 2) * 1.0 for i in range(40)}
    assert math.isclose(power.paired_sd(scores, k=1, rho=0.0), math.sqrt(2) * 0.5, rel_tol=0.02)
    seed = {"status": "ok", "per_task": scores, "eval": {"holdout": {"tasks": scores}}}
    p = tmp_path / "seed.json"
    p.write_text(json.dumps(seed))
    assert power.main(["--seed-json", str(p), "--targets", "0.05", "0.10", "--sims", "300"]) == 0
    out = capsys.readouterr().out
    assert "MDE" in out and "+0.05" in out and "+0.10" in out
    assert power.main(["--synthetic", "--p", "0.3", "--k", "3", "--sims", "200"]) == 0
