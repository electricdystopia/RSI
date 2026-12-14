"""LoRA training wrapper: command construction and guards only; subprocess is always mocked."""

from __future__ import annotations

import json
import sys

import pytest

from rsi import cli
from rsi.distill import train as T
from rsi.distill.train import TrainError, fuse_adapter, train_lora


def make_data(d, n_train=10, n_valid=2, manifest=None):
    d.mkdir(parents=True, exist_ok=True)
    row = json.dumps({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]})
    (d / "train.jsonl").write_text("\n".join([row] * n_train) + ("\n" if n_train else ""))
    (d / "valid.jsonl").write_text("\n".join([row] * n_valid) + "\n")
    if manifest is not None:
        (d / "manifest.json").write_text(json.dumps(manifest))
    return d


def test_command_exact_flags(tmp_path):
    data = make_data(tmp_path / "d")
    r = train_lora(data, tmp_path / "o", epochs=2, batch_size=2, dry_run=True, extra_args=["--seed", "3"])
    assert r["iters"] == 10
    assert r["command"] == [
        sys.executable, "-m", "mlx_lm", "lora",
        "--model", "mlx-community/Qwen3-4B-4bit",
        "--train",
        "--data", str(data.resolve()),
        "--iters", "10",
        "--batch-size", "2",
        "--num-layers", "16",
        "--learning-rate", "1e-05",
        "--max-seq-length", "4096",
        "--adapter-path", str(tmp_path / "o" / "adapters"),
        "--save-every", "10",
        "--steps-per-eval", "10",
        "--mask-prompt",
        "--grad-checkpoint",
        "--seed", "3",
    ]  # fmt: skip
    assert not (tmp_path / "o").exists()  # dry run writes nothing


def test_flags_off(tmp_path):
    data = make_data(tmp_path / "d")
    cmd = train_lora(data, tmp_path / "o", mask_prompt=False, grad_checkpoint=False, dry_run=True)["command"]
    assert "--mask-prompt" not in cmd and "--grad-checkpoint" not in cmd


def test_iters_derivation(tmp_path):
    data = make_data(tmp_path / "d", n_train=7)
    assert train_lora(data, tmp_path / "o", epochs=2, batch_size=2, dry_run=True)["iters"] == 7
    assert train_lora(data, tmp_path / "o", iters=5, dry_run=True)["iters"] == 5
    assert T.derive_iters(0.01, 3, 4) == 1


@pytest.mark.parametrize("split", ["holdout", "ood", "test"])
def test_sealed_split_refused(tmp_path, split):
    data = make_data(tmp_path / "d", manifest={"splits": ["evolve", split]})
    with pytest.raises(TrainError, match="sealed"):
        train_lora(data, tmp_path / "o", dry_run=True)


def test_empty_train_and_missing_valid(tmp_path):
    with pytest.raises(TrainError):
        train_lora(make_data(tmp_path / "a", n_train=0), tmp_path / "o")
    d = make_data(tmp_path / "b")
    (d / "valid.jsonl").unlink()
    with pytest.raises(TrainError, match="valid"):
        train_lora(d, tmp_path / "o")


def test_config_written_before_subprocess(tmp_path, monkeypatch):
    data = make_data(tmp_path / "d", manifest={"splits": ["evolve"]})
    out = tmp_path / "o"
    seen = {}

    class FakeProc:
        stdout = iter(["step 1\n", "step 2\n"])

        def wait(self):
            return 0

    def fake_popen(cmd, **kw):
        seen["cmd"] = cmd
        seen["cfg"] = json.loads((out / "train_config.json").read_text())  # must already exist
        return FakeProc()

    monkeypatch.setattr(T.subprocess, "Popen", fake_popen)
    r = train_lora(data, out, epochs=1)
    assert r["returncode"] == 0 and r["iters"] == 10
    assert seen["cmd"] == r["command"]
    cfg = seen["cfg"]
    assert cfg["n_train"] == 10 and cfg["n_valid"] == 2 and cfg["iters"] == 10
    assert len(cfg["data_manifest_sha256"]) == 64 and "mlx_lm_version" in cfg
    assert (out / "train.log").read_text() == "step 1\nstep 2\n"


def test_fuse_dry_and_run(tmp_path, monkeypatch):
    r = fuse_adapter("m", "a", tmp_path / "f", dry_run=True)
    assert r["command"][1:] == [
        "-m", "mlx_lm", "fuse", "--model", "m", "--adapter-path", "a", "--save-path", str(tmp_path / "f"),
    ]  # fmt: skip
    monkeypatch.setattr(T.subprocess, "call", lambda cmd: 0)
    assert fuse_adapter("m", "a", tmp_path / "f")["returncode"] == 0


def test_cli_dry_run(tmp_path, capsys):
    data = make_data(tmp_path / "d")
    rc = cli.main(["distill", "train", "--data", str(data), "--out", str(tmp_path / "o"), "--dry-run", "--epochs", "1"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "mlx_lm lora" in out and "--iters 10" in out and "--mask-prompt" in out


def test_cli_export_delegates(monkeypatch):
    got = {}
    monkeypatch.setattr("rsi.distill.export.main", lambda argv: got.setdefault("argv", argv) and 0)
    assert cli.main(["distill", "export", "--out", "x", "--problem", "bbeh"]) == 0
    assert got["argv"] == ["--out", "x", "--problem", "bbeh"]
