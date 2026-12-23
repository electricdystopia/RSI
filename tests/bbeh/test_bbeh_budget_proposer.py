"""--proposer-model plumbing and the spend ledger / budget gate of experiments/bbh/compare_live.py (offline only)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def cl(bbeh_offline):
    return _load("bbeh_cl_budget", "experiments/bbeh/compare_live.py")._impl


@pytest.fixture
def budget(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_SPEND_LEDGER", str(tmp_path / "sub" / "ledger.jsonl"))
    monkeypatch.delenv("RSI_BUDGET_USD", raising=False)
    return _load("budget_mod", "scripts/budget.py")


def test_proposer_model_default_none(cl):
    a = cl.parse_args(["--benchmark", "bbeh", "--arm", "seed", "--offline"])
    assert a.proposer_model is None and a.model == "claude:haiku"


def _fake_get_llm(cl, monkeypatch):
    built = []

    def fake(model, **kw):
        obj = SimpleNamespace(model=model, kw=kw)
        built.append(obj)
        return obj

    monkeypatch.setattr(cl, "get_llm", fake)
    return built


def test_make_llms_default_shares_one_llm(cl, monkeypatch):
    built = _fake_get_llm(cl, monkeypatch)
    a = cl.parse_args(["--benchmark", "bbeh", "--arm", "rrsi"])
    llm, prop = cl.make_llms(a, None, "rrsi")
    assert llm is prop and len(built) == 1 and built[0].model == "claude:haiku"


def test_make_llms_split_proposer(cl, monkeypatch):
    _fake_get_llm(cl, monkeypatch)
    a = cl.parse_args(
        ["--benchmark", "bbeh", "--arm", "rrsi", "--proposer-model", "claude:opus", "--cache-dir", "/tmp/c"]
    )
    llm, prop = cl.make_llms(a, None, "rrsi")
    assert llm is not prop and llm.model == "claude:haiku" and prop.model == "claude:opus"
    assert prop.kw == {"cache_dir": "/tmp/c", "timeout_s": a.llm_timeout, "retries": a.llm_retries}


def test_metaharness_uses_proposer_llm(cl, monkeypatch, tmp_path):
    a = cl.parse_args(["--benchmark", "bbeh", "--arm", "metaharness", "--proposer-model", "mock:x"])
    with pytest.raises(SystemExit, match="claude:"):
        cl._search_metaharness(a, SimpleNamespace(search_cap=lambda: None), None, object(), object(), tmp_path)


def test_offline_records_both_models(cl, tmp_path):
    assert (
        cl.main(
            [
                "--benchmark",
                "bbeh",
                "--arm",
                "seed",
                "--offline",
                "--out-dir",
                str(tmp_path),
                "--proposer-model",
                "claude:opus",
                "--evolve",
                "2",
                "--holdout",
                "2",
                "--ood",
                "2",
            ]
        )
        == 0
    )
    out = json.loads((tmp_path / "seed.json").read_text())
    assert out["model"] == "bbh-sim + mocks" and out["task_model"] == "bbh-sim" and out["proposer_model"] == "mocks"


def test_budget_status_check_record(budget, capsys):
    assert budget.main(["status"]) == 0
    assert "remaining $150.00" in capsys.readouterr().out
    assert budget.main(["record", "--arm", "rrsi", "--cap", "8", "--spent", "6.5", "--calls", "10", "--note", "n"]) == 0
    row = json.loads(Path(budget.ledger_path()).read_text().splitlines()[0])
    assert set(row) == {"date", "arm", "cap", "est_usd_spent", "calls", "note"} and row["est_usd_spent"] == 6.5
    assert budget.main(["--budget", "10", "check", "--cap", "3.5"]) == 0
    assert budget.main(["--budget", "10", "check", "--cap", "3.6"]) == 2
    assert "exceeds remaining" in capsys.readouterr().err


def test_budget_env_override(budget, monkeypatch):
    monkeypatch.setenv("RSI_BUDGET_USD", "5")
    assert budget.total_budget() == 5.0 and budget.check(6)[0] is False and budget.check(5)[0] is True


def test_live_run_needs_cap_and_budget(cl, budget, monkeypatch, tmp_path):
    a = cl.parse_args(["--benchmark", "bbeh", "--arm", "seed", "--out-dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="cap is required"):
        cl.run_arm(a, "seed")
    monkeypatch.setenv("RSI_BUDGET_USD", "1")
    a = cl.parse_args(["--benchmark", "bbeh", "--arm", "seed", "--cap", "2", "--out-dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="exceeds remaining"):
        cl.run_arm(a, "seed")
    assert not Path(budget.ledger_path()).exists()


def test_offline_run_skips_ledger(cl, budget, tmp_path):
    assert (
        cl.main(
            [
                "--benchmark",
                "bbeh",
                "--arm",
                "seed",
                "--offline",
                "--out-dir",
                str(tmp_path),
                "--evolve",
                "2",
                "--holdout",
                "2",
                "--ood",
                "2",
            ]
        )
        == 0
    )
    assert not Path(budget.ledger_path()).exists()


def test_live_arm_records_spend(cl, budget, monkeypatch, tmp_path):
    monkeypatch.setattr(cl, "make_llms", lambda a, s, arm: (_ for _ in ()).throw(RuntimeError("stop")))
    a = cl.parse_args(["--benchmark", "bbeh", "--arm", "seed", "--cap", "2", "--out-dir", str(tmp_path)])
    with pytest.raises(RuntimeError):  # failure before the arm runs: nothing spent, nothing recorded
        cl.run_arm(a, "seed")

    class Fake:
        def __init__(self):
            self.meter = SimpleNamespace(total=lambda: SimpleNamespace(cost_usd=1.25, calls=7))
            self.hits = 0

    monkeypatch.setattr(cl, "make_llms", lambda a, s, arm: (Fake(), None))
    monkeypatch.setitem(cl.ARM_FN, "seed", lambda *x, **k: None)
    out = cl.run_arm(a, "seed")
    row = json.loads(Path(budget.ledger_path()).read_text().splitlines()[-1])
    assert out["usd"] == 1.25 and row["est_usd_spent"] == 1.25 and row["calls"] == 7 and row["arm"] == "seed"


def test_cap_is_enforced_on_every_call_not_just_between_phases(cl):
    import types

    spent = {"usd": 0.0}

    class Meter:
        def total(self):
            return types.SimpleNamespace(cost_usd=spent["usd"], calls=0)

    class Fake:
        meter = Meter()

        def complete(self, *a, **k):
            spent["usd"] += 1.0
            return "ok"

    llm = Fake()
    ctx = cl.Ctx(types.SimpleNamespace(cap=2.5, eval_reserve=0.3), "seed", [llm])
    llm.complete(), llm.complete(), llm.complete()  # spend 0, 1, 2 before each call: allowed
    with pytest.raises(cl.CapReached):
        llm.complete()  # 3.0 >= 2.5
    assert ctx.usd() == 3.0


def test_cap_stop_inside_real_domain_is_missing_not_a_zero_score(cl, tmp_path):
    """A stop raised inside the BBEH harness is caught there; it must not be scored (or cached) as a wrong answer."""
    import tempfile

    from rsi.core.llm import LLM, CachedLLM, LLMResponse, Usage

    class Paid(LLM):
        name = "paid"

        def _complete(self, prompt, *, system, max_tokens, seed):
            return LLMResponse(text="Answer: x", usage=Usage(1, 1, 1, 1.0, 0.0), model="m")

    a = cl.parse_args(["--benchmark", "bbeh", "--arm", "seed", "--model", "claude:haiku", "--cap", "2.5"])
    _, suite = cl.build_suite(a, "seed")
    llm = CachedLLM(Paid(), cache_dir=tempfile.mkdtemp())
    cl.Ctx(a, "seed", [llm])
    dom = a.P.domain_cls(suite)
    with pytest.raises(cl.CapReached, match="incomplete"):
        cl.split_eval(dom, llm, dom.seed_artifact(), "ood", 1, 4)


def test_eval_splits_are_nested_so_a_bigger_study_reuses_the_cache(cl):
    """Growing --holdout/--ood must only add tasks (cached replies stay valid) and never touch evolve."""

    def ids(h, o, e=12):
        a = cl.parse_args(
            [
                "--benchmark",
                "bbeh",
                "--arm",
                "seed",
                "--offline",
                "--holdout",
                str(h),
                "--ood",
                str(o),
                "--evolve",
                str(e),
            ]
        )
        return {sp: set(cl.build_suite(a, "seed")[1].splits[sp]) for sp in ("evolve", "holdout", "ood")}

    small, big = ids(10, 10), ids(24, 24)
    assert small["holdout"] < big["holdout"] and small["ood"] < big["ood"]
    assert small["evolve"] == big["evolve"] and not (big["evolve"] & big["holdout"])
