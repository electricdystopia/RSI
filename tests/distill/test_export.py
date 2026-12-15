"""SFT export, offline: BBEHSimModel / MockLLM only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "bbeh"))
from bbeh_fixture import build  # noqa: E402

from rsi.core import MockLLM  # noqa: E402
from rsi.distill.export import ExportError, export_sft, main  # noqa: E402
from rsi.domains.bbeh import BBEHDomain, BBEHSimModel, make_suite  # noqa: E402


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("cache")
    kw = {"cache_dir": root, "manifest": build(root), "download": False}
    suite = make_suite(
        ["multistep_arithmetic", "web_of_lies", "word_sorting"],
        ["object_counting", "hyperbaton"],
        per_family={"evolve": 4, "holdout": 3, "ood": 3},
        **kw,
    )
    return BBEHDomain(suite), BBEHSimModel(suite)


def read(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def test_export_basic(env, tmp_path):
    dom, sim = env
    m = export_sft(dom, dom.tasks, dom.seed_artifact(), sim, tmp_path, n_samples=3, keep_per_task=2, valid_frac=0.25)
    train, valid = read(tmp_path / "train.jsonl"), read(tmp_path / "valid.jsonl")
    assert train and valid and m["n_train"] == len(train) and m["n_valid"] == len(valid)
    for row in train + valid:
        roles = [x["role"] for x in row["messages"]]
        assert roles[-2:] == ["user", "assistant"] and "ANSWER:" in row["messages"][-1]["content"]
    # exact prompt the harness sent
    art = dom.seed_artifact()
    assert row["messages"][0]["content"] == art["prompts/system.md"]
    assert set(m["train_task_ids"]).isdisjoint(m["valid_task_ids"])
    assert m["harness_hash"] == art.id and m["teacher"] == sim.name
    assert all(d["teacher_pass_rate"] <= 1 for d in m["families"].values())
    assert (tmp_path / "manifest.json").exists()


def test_only_correct_kept_and_keep_per_task(env, tmp_path):
    dom, _ = env
    # teacher always wrong -> nothing exported
    wrong = MockLLM(lambda p, s, seed, i: "ANSWER: definitely-not-it", name="wrong")
    m = export_sft(dom, dom.tasks, dom.seed_artifact(), wrong, tmp_path, n_samples=2)
    assert m["n_train"] == m["n_valid"] == 0 and m["totals"]["dropped"] > 0
    # oracle teacher, shorter preferred, cap per task
    tgt = {t.input: t.target for t in dom.tasks.tasks.values()}

    def oracle(p, s, seed, i):
        q = next(q for q in tgt if q in p)
        return ("pad " * (seed % 3 + 1)) + f"ANSWER: {tgt[q]}"

    out = tmp_path / "o"
    m = export_sft(dom, dom.tasks, dom.seed_artifact(), MockLLM(oracle), out, n_samples=3, keep_per_task=1)
    rows = read(out / "train.jsonl") + read(out / "valid.jsonl")
    assert len(rows) == len(m["task_ids"]) and all(r["messages"][-1]["content"].startswith("pad ANSWER") for r in rows)


def test_identical_samples_are_deduplicated(env, tmp_path):
    dom, _ = env
    tgt = {t.input: t.target for t in dom.tasks.tasks.values()}

    def same(p, s, seed, i):  # a temperature-0 teacher: every sample identical
        q = next(q for q in tgt if q in p)
        return f"ANSWER: {tgt[q]}"

    m = export_sft(dom, dom.tasks, dom.seed_artifact(), MockLLM(same), tmp_path, n_samples=3, keep_per_task=2)
    rows = read(tmp_path / "train.jsonl") + read(tmp_path / "valid.jsonl")
    assert len(rows) == len(m["task_ids"])  # one per task, not two
    assert len({json.dumps(r, sort_keys=True) for r in rows}) == len(rows)
    assert m["totals"]["duplicates"] == 2 * len(m["task_ids"])


def test_too_long_dropped(env, tmp_path):
    dom, sim = env
    m = export_sft(dom, dom.tasks, dom.seed_artifact(), sim, tmp_path, n_samples=2, max_seq_chars=50)
    assert m["n_train"] + m["n_valid"] == 0 and m["totals"]["too_long"] > 0


@pytest.mark.parametrize("split", ["holdout", "ood", "test"])
def test_sealed_splits_refused(env, tmp_path, split):
    dom, sim = env
    with pytest.raises(ExportError, match="sealed"):
        export_sft(dom, dom.tasks, dom.seed_artifact(), sim, tmp_path, splits=("evolve", split))
    assert not (tmp_path / "train.jsonl").exists()


def test_unsealed_suite_still_refuses(env, tmp_path):
    dom, sim = env
    dom.tasks.unseal()
    try:
        with pytest.raises(ExportError, match="sealed"):
            export_sft(dom, dom.tasks, dom.seed_artifact(), sim, tmp_path, splits=("holdout",))
    finally:
        dom.tasks.seal("holdout", "ood", "test")


def test_no_leak_into_sealed(env, tmp_path):
    dom, sim = env
    m = export_sft(dom, dom.tasks, dom.seed_artifact(), sim, tmp_path, n_samples=2)
    sealed = [t for s in ("holdout", "ood", "test") for t in dom.tasks.split(s, allow_sealed=True)]
    assert sealed
    ids = {t.id for t in sealed}
    assert not ids & set(m["task_ids"])
    text = (tmp_path / "train.jsonl").read_text() + (tmp_path / "valid.jsonl").read_text()
    for t in sealed:
        assert t.id not in text and str(t.input) not in text


def test_overlapping_task_excluded(env, tmp_path):
    from rsi.core.tasks import Task, TaskSuite

    dom, sim = env
    t = dom.tasks.split("evolve")[0]
    dupe = Task("dupe-1", t.input, t.target, t.family)
    ho = dom.tasks.split("holdout", allow_sealed=True)[0]
    leaky = Task("leaky", ho.input, ho.target, ho.family)
    suite = TaskSuite(
        [*dom.tasks.tasks.values(), dupe, leaky],
        {**dom.tasks.splits, "evolve": [*dom.tasks.splits["evolve"], "dupe-1", "leaky"]},
    )
    d2 = BBEHDomain(suite)
    m = export_sft(d2, suite, d2.seed_artifact(), sim, tmp_path, n_samples=1)
    assert "leaky" in m["excluded_sealed_overlap"] and "leaky" not in m["task_ids"]


def test_resume_skips_done(env, tmp_path):
    dom, sim = env
    llm = MockLLM(sim._respond, name=sim.name)
    export_sft(dom, dom.tasks, dom.seed_artifact(), llm, tmp_path, n_samples=2)
    n = len(llm.calls)
    assert n > 0
    export_sft(dom, dom.tasks, dom.seed_artifact(), llm, tmp_path, n_samples=2)
    assert len(llm.calls) == n
    with pytest.raises(ExportError, match="different config"):
        export_sft(dom, dom.tasks, dom.seed_artifact(), llm, tmp_path, n_samples=3)


def test_resume_after_partial(env, tmp_path):
    dom, sim = env
    full = export_sft(dom, dom.tasks, dom.seed_artifact(), sim, tmp_path / "a", n_samples=2)
    # simulate a crash: keep header + first 3 tasks
    src = (tmp_path / "a" / "progress.jsonl").read_text().splitlines()
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "progress.jsonl").write_text("\n".join(src[:4]) + "\n")
    again = export_sft(dom, dom.tasks, dom.seed_artifact(), sim, tmp_path / "b", n_samples=2)
    assert again["n_train"] + again["n_valid"] == full["n_train"] + full["n_valid"]


def test_cli_extra_body_reaches_get_llm(env, tmp_path, monkeypatch):
    import rsi.cli
    import rsi.core.llm

    dom, sim = env
    seen = {}

    def fake_get_llm(spec, **kw):
        seen.update(spec=spec, **kw)
        return sim

    monkeypatch.setattr(rsi.cli, "load_problem", lambda *a, **k: (dom, dom.seed_artifact(), sim))
    monkeypatch.setattr(rsi.core.llm, "get_llm", fake_get_llm)
    body = '{"chat_template_kwargs": {"enable_thinking": false}}'
    rc = main(
        [
            "--problem",
            "bbeh",
            "--teacher",
            "local:m@http://x",
            "--out",
            str(tmp_path),
            "--n-samples",
            "1",
            "--extra-body",
            body,
        ]
    )
    assert rc == 0 and seen["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


def test_cli_help(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0 and "--splits" in capsys.readouterr().out
