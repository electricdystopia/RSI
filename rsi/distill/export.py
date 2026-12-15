"""Export graded teacher trajectories as MLX-LM chat SFT data (rejection sampling under a harness).

For each task of the allowed (decision) splits the teacher answers ``n_samples`` times through the harness; each
sample is graded by the domain's locked grader and only samples with ``score >= min_score`` survive. The (system,
user, assistant) triple is exactly what the harness sent to the model and what came back, so a student trained on it
learns to answer under the harness prompts. Sealed splits (holdout, ood, test, or anything the suite sealed) can
never be exported, and tasks whose id or input text also occurs in a sealed split are excluded.

Resumable: every finished task is appended to ``progress.jsonl``; a rerun skips those tasks.
"""

from __future__ import annotations

import argparse
import json
import random
import threading
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..core.artifact import Artifact
from ..core.domain import Domain
from ..core.llm import LLM
from ..core.tasks import SEALED_SPLITS, Task

DEFAULT_MAX_SEQ_CHARS = 24000


class ExportError(ValueError):
    """The export request is not allowed (sealed split) or inconsistent with an existing progress file."""


class _Recorder:
    """Pass-through to the teacher that records every call of one rollout; injects ``max_tokens`` if unset."""

    def __init__(self, llm: LLM, max_tokens: int | None) -> None:
        self._llm = llm
        self._max_tokens = max_tokens
        self._lock = threading.Lock()
        self.calls: list[dict] = []

    def complete(self, prompt, **kw):
        if kw.get("max_tokens") is None and self._max_tokens is not None:
            kw["max_tokens"] = self._max_tokens
        resp = self._llm.complete(prompt, **kw)
        if resp.ok:
            with self._lock:
                self.calls.append({"system": kw.get("system") or "", "user": str(prompt), "assistant": resp.text})
        return resp

    def __getattr__(self, name):
        return getattr(self._llm, name)


def _check_splits(domain: Domain, splits: Sequence[str]) -> list[str]:
    suite = domain.tasks
    out = []
    for s in splits:
        if s in SEALED_SPLITS or suite.is_sealed(s):
            raise ExportError(f"split {s!r} is sealed and can never be exported (sealed: {sorted(SEALED_SPLITS)})")
        if s not in suite.splits:
            raise ExportError(f"unknown split {s!r}; suite has {sorted(suite.splits)}")
        out.append(s)
    return out


def _sealed_leaks(domain: Domain) -> tuple[set[str], set[str]]:
    """Task ids and input texts of every sealed split (looked at only to exclude overlaps)."""
    suite = domain.tasks
    names = {s for s in suite.splits if s in SEALED_SPLITS or suite.is_sealed(s)}
    ids: set[str] = set()
    texts: set[str] = set()
    for n in names:
        for t in suite.split(n, allow_sealed=True):
            ids.add(t.id)
            texts.add(str(t.input))
    return ids, texts


def _load_artifact(harness) -> Artifact:
    return harness if isinstance(harness, Artifact) else Artifact.from_dir(Path(harness))


def _read_progress(path: Path) -> tuple[dict | None, dict[str, dict]]:
    head, done = None, {}
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if "__config__" in d:
                head = d["__config__"]
            else:
                done[d["task_id"]] = d
    return head, done


def export_sft(
    domain: Domain,
    suite,
    harness_dir_or_artifact,
    teacher_llm: LLM,
    out_dir,
    *,
    splits: Sequence[str] = ("evolve",),
    n_samples: int = 4,
    max_tokens: int = 4096,
    min_score: float = 1.0,
    keep_per_task: int = 2,
    valid_frac: float = 0.1,
    seed: int = 0,
    max_seq_chars: int = DEFAULT_MAX_SEQ_CHARS,
    workers: int = 1,
) -> dict:
    """Write ``train.jsonl``, ``valid.jsonl``, ``manifest.json`` (and ``progress.jsonl``) to ``out_dir``.

    ``suite`` is the TaskSuite to draw tasks from (normally ``domain.tasks``). Returns the manifest dict.
    Raises :class:`ExportError` if ``splits`` contains a sealed split.
    """
    if suite is not domain.tasks:
        domain = _with_suite(domain, suite)
    splits = _check_splits(domain, splits)
    artifact = _load_artifact(harness_dir_or_artifact)
    if (err := getattr(domain, "validate_artifact", lambda a: None)(artifact)) is not None:
        raise ExportError(f"invalid harness: {err}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    sealed_ids, sealed_texts = _sealed_leaks(domain)
    tasks: list[Task] = []
    excluded_overlap: list[str] = []
    seen: set[str] = set()
    for s in splits:
        for t in domain.tasks.split(s):  # never allow_sealed
            if t.id in seen:
                continue
            seen.add(t.id)
            if t.id in sealed_ids or str(t.input) in sealed_texts:
                excluded_overlap.append(t.id)
            else:
                tasks.append(t)

    config = {
        "harness_hash": artifact.id,
        "teacher": getattr(teacher_llm, "name", type(teacher_llm).__name__),
        "seed": seed,
        "n_samples": n_samples,
        "max_tokens": max_tokens,
        "min_score": min_score,
        "keep_per_task": keep_per_task,
        "max_seq_chars": max_seq_chars,
        "splits": list(splits),
        "domain": domain.name,
    }
    prog_path = out / "progress.jsonl"
    head, done = _read_progress(prog_path)
    if head is not None and head != config:
        raise ExportError(f"{prog_path} was written with a different config {head}; use a new out_dir")
    if head is None:
        with prog_path.open("a") as f:
            f.write(json.dumps({"__config__": config}) + "\n")

    lock = threading.Lock()

    def work(task: Task) -> None:
        samples, n_infra = [], 0
        for j in range(n_samples):
            rec = _Recorder(teacher_llm, max_tokens)
            tr = domain.run(artifact, task, seed=seed * 10_000 + j, llm=rec)  # type: ignore[arg-type]
            if tr.error and tr.error.startswith("infra:"):
                n_infra += 1
                continue
            call = rec.calls[-1] if rec.calls else None
            samples.append(
                {
                    "score": tr.score,
                    "error": tr.error,
                    "n_calls": len(rec.calls),
                    "call": call,
                    "tokens": tr.tokens,
                }
            )
        if n_infra == n_samples:  # nothing gradable: leave the task for the next run
            return
        passed, too_long, kept = [], 0, []
        for s in samples:
            if s["error"] or s["call"] is None or s["score"] < min_score:
                continue
            c = s["call"]
            if len(c["system"]) + len(c["user"]) + len(c["assistant"]) > max_seq_chars:
                too_long += 1
                continue
            passed.append(c)
        passed.sort(key=lambda c: len(c["assistant"]))
        # identical completions (e.g. a temperature-0 teacher) would be trained on twice: keep one of each
        seen, n_duplicate = set(), 0
        for c in passed:
            key = (c["system"], c["user"], c["assistant"])
            if key in seen:
                n_duplicate += 1
            elif len(kept) < keep_per_task:
                seen.add(key)
                kept.append(c)
        row = {
            "task_id": task.id,
            "family": task.family,
            "n_samples": len(samples),
            "n_infra": n_infra,
            "n_pass": len(passed) + too_long,
            "n_too_long": too_long,
            "n_duplicate": n_duplicate,
            "n_multi_call": sum(1 for s in samples if s["n_calls"] > 1),
            "kept": kept,
        }
        with lock:
            with prog_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            done[task.id] = row

    todo = [t for t in tasks if t.id not in done]
    if workers > 1:
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(work, todo))
    else:
        for t in todo:
            work(t)

    rows = [done[t.id] for t in tasks if t.id in done]
    with_kept = sorted(r["task_id"] for r in rows if r["kept"])
    rng = random.Random(f"{seed}:split")
    shuffled = list(with_kept)
    rng.shuffle(shuffled)
    n_valid = 0
    if valid_frac > 0 and len(shuffled) >= 2:
        n_valid = min(len(shuffled) - 1, max(1, round(valid_frac * len(shuffled))))
    valid_ids = set(shuffled[:n_valid])
    by_id = {r["task_id"]: r for r in rows}

    def msgs(c: dict) -> dict:
        m = [{"role": "system", "content": c["system"]}] if c["system"] else []
        return {
            "messages": m + [{"role": "user", "content": c["user"]}, {"role": "assistant", "content": c["assistant"]}]
        }

    counts = {"train": 0, "valid": 0}
    with (out / "train.jsonl").open("w") as ft, (out / "valid.jsonl").open("w") as fv:
        for tid in sorted(with_kept):
            name, f = ("valid", fv) if tid in valid_ids else ("train", ft)
            for c in by_id[tid]["kept"]:
                f.write(json.dumps(msgs(c)) + "\n")
                counts[name] += 1

    fams: dict[str, dict] = {}
    for r in rows:
        d = fams.setdefault(
            r["family"],
            {
                "tasks": 0,
                "tasks_kept": 0,
                "samples": 0,
                "samples_passed": 0,
                "kept": 0,
                "dropped": 0,
                "too_long": 0,
                "duplicates": 0,
            },
        )
        d["tasks"] += 1
        d["tasks_kept"] += bool(r["kept"])
        d["samples"] += r["n_samples"]
        d["samples_passed"] += r["n_pass"]
        d["kept"] += len(r["kept"])
        d["too_long"] += r["n_too_long"]
        d["duplicates"] += r.get("n_duplicate", 0)
        d["dropped"] += r["n_samples"] - len(r["kept"])
    for d in fams.values():
        d["teacher_pass_rate"] = round(d["samples_passed"] / d["samples"], 4) if d["samples"] else 0.0
    manifest = {
        **config,
        "n_train": counts["train"],
        "n_valid": counts["valid"],
        "train_task_ids": sorted(set(with_kept) - valid_ids),
        "valid_task_ids": sorted(valid_ids),
        "task_ids": [t.id for t in tasks],
        "tasks_pending": [t.id for t in tasks if t.id not in done],
        "tasks_without_kept_samples": sorted(r["task_id"] for r in rows if not r["kept"]),
        "excluded_sealed_overlap": sorted(excluded_overlap),
        "families": fams,
        "totals": dict(
            Counter({k: sum(d[k] for d in fams.values()) for k in ("kept", "dropped", "too_long", "duplicates")})
        ),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def _with_suite(domain: Domain, suite) -> Domain:
    """A shallow copy of ``domain`` bound to ``suite`` (so the sealed checks use the suite the caller names)."""
    import copy

    d = copy.copy(domain)
    d.tasks = suite
    return d


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m rsi.distill.export",
        description="Export teacher trajectories (rejection-sampled, locked-grader) as MLX-LM chat SFT data.",
    )
    ap.add_argument("--problem", default="bbeh", help="agentqa | bbh | bbeh | path/to/file.py:factory")
    ap.add_argument(
        "--teacher", default="sim", help="sim (offline) | claude:sonnet | api:opus | local:... (any rsi LLM spec)"
    )
    ap.add_argument("--harness", default=None, help="harness directory (default: the domain's seed harness)")
    ap.add_argument("--out", required=True, help="output directory (resumable)")
    ap.add_argument("--splits", nargs="+", default=["evolve"], help="decision splits only; sealed splits are refused")
    ap.add_argument("--n-samples", type=int, default=4)
    ap.add_argument("--keep-per-task", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--min-score", type=float, default=1.0)
    ap.add_argument("--valid-frac", type=float, default=0.1)
    ap.add_argument("--max-seq-chars", type=int, default=DEFAULT_MAX_SEQ_CHARS)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", default=None, help="LLM disk-cache directory")
    ap.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="teacher sampling temperature for local: specs (default: the backend's 0.0, which makes samples identical)",
    )
    ap.add_argument(
        "--extra-body",
        default=None,
        help='JSON merged into local: requests, e.g. \'{"chat_template_kwargs": {"enable_thinking": false}}\'',
    )
    a = ap.parse_args(argv)

    from ..cli import load_problem
    from ..core.llm import get_llm

    dom, seed_art, sim = load_problem(a.problem, seed=a.seed)
    kw = {"extra_body": json.loads(a.extra_body)} if a.extra_body else {}
    if a.temperature is not None:
        kw["temperature"] = a.temperature
    teacher = sim if a.teacher == "sim" else get_llm(a.teacher, cache_dir=a.cache, **kw)
    harness = a.harness or seed_art
    try:
        m = export_sft(
            dom,
            dom.tasks,
            harness,
            teacher,
            a.out,
            splits=a.splits,
            n_samples=a.n_samples,
            max_tokens=a.max_tokens,
            min_score=a.min_score,
            keep_per_task=a.keep_per_task,
            valid_frac=a.valid_frac,
            seed=a.seed,
            max_seq_chars=a.max_seq_chars,
            workers=a.workers,
        )
    except ExportError as e:
        print(f"error: {e}")
        return 2
    print(json.dumps({k: m[k] for k in ("n_train", "n_valid", "totals", "tasks_pending")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
