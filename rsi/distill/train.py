"""LoRA training wrapper around ``python -m mlx_lm lora`` for the SFT data written by :mod:`rsi.distill.export`.

Nothing here imports mlx: the command is built and run as a subprocess, so it is cheap to test with a mock.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path

from ..core.tasks import SEALED_SPLITS

DEFAULT_MODEL = "mlx-community/Qwen3-4B-4bit"


class TrainError(Exception):
    """The training data or request is not acceptable."""


def _count_lines(p: Path) -> int:
    with p.open() as f:
        return sum(1 for line in f if line.strip())


def validate_data(data_dir: str | Path) -> dict:
    """Check ``data_dir``; returns ``{n_train, n_valid, manifest_sha256, manifest_splits}``."""
    d = Path(data_dir)
    train, valid = d / "train.jsonl", d / "valid.jsonl"
    if not train.is_file() or _count_lines(train) == 0:
        raise TrainError(f"{train} is missing or empty")
    if not valid.is_file():
        raise TrainError(f"{valid} is missing (mlx_lm requires valid.jsonl)")
    out = {"n_train": _count_lines(train), "n_valid": _count_lines(valid), "manifest_sha256": None}
    man = d / "manifest.json"
    if man.is_file():
        raw = man.read_bytes()
        out["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
        splits = json.loads(raw).get("splits") or []
        bad = [s for s in splits if s in SEALED_SPLITS]
        if bad:
            raise TrainError(f"manifest lists sealed split(s) {bad}; refusing to train on sealed data")
    return out


def derive_iters(epochs: float, n_train: int, batch_size: int) -> int:
    return max(1, math.ceil(epochs * n_train / batch_size))


def mlx_lm_version() -> str | None:
    try:
        return metadata.version("mlx-lm")
    except metadata.PackageNotFoundError:
        return None


def build_command(
    data_dir: str | Path,
    adapter_path: str | Path,
    *,
    model: str,
    iters: int,
    batch_size: int,
    num_layers: int,
    learning_rate: float,
    max_seq_length: int,
    mask_prompt: bool,
    grad_checkpoint: bool,
    extra_args: Sequence[str] = (),
) -> list[str]:
    every = max(1, min(100, iters))
    cmd = [
        sys.executable, "-m", "mlx_lm", "lora",
        "--model", model,
        "--train",
        "--data", str(data_dir),
        "--iters", str(iters),
        "--batch-size", str(batch_size),
        "--num-layers", str(num_layers),
        "--learning-rate", str(learning_rate),
        "--max-seq-length", str(max_seq_length),
        "--adapter-path", str(adapter_path),
        "--save-every", str(every),
        "--steps-per-eval", str(every),
    ]  # fmt: skip
    if mask_prompt:
        cmd.append("--mask-prompt")
    if grad_checkpoint:
        cmd.append("--grad-checkpoint")
    return cmd + list(extra_args)


def _run_streaming(cmd: list[str], log_path: Path) -> int:
    with log_path.open("w") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            log.write(line)
            log.flush()
            sys.stdout.write(line)
        return proc.wait()


def train_lora(
    data_dir: str | Path,
    out_dir: str | Path,
    *,
    model: str = DEFAULT_MODEL,
    iters: int | None = None,
    epochs: float = 2,
    batch_size: int = 1,
    num_layers: int = 16,
    learning_rate: float = 1e-5,
    max_seq_length: int = 4096,
    mask_prompt: bool = True,
    grad_checkpoint: bool = True,
    dry_run: bool = False,
    extra_args: Sequence[str] = (),
) -> dict:
    """Fine-tune a LoRA adapter on ``data_dir`` (train.jsonl/valid.jsonl) into ``out_dir/adapters``.

    ``iters`` defaults to ``ceil(epochs * n_train / batch_size)``. ``train_config.json`` is written before the
    subprocess starts. With ``dry_run`` nothing is written or run; the command is returned.
    """
    info = validate_data(data_dir)
    n_iters = iters if iters is not None else derive_iters(epochs, info["n_train"], batch_size)
    out = Path(out_dir)
    adapter = out / "adapters"
    cmd = build_command(
        Path(data_dir).resolve(), adapter, model=model, iters=n_iters, batch_size=batch_size, num_layers=num_layers,
        learning_rate=learning_rate, max_seq_length=max_seq_length, mask_prompt=mask_prompt,
        grad_checkpoint=grad_checkpoint, extra_args=extra_args,
    )  # fmt: skip
    res = {
        "adapter_path": str(adapter),
        "iters": n_iters,
        "command": cmd,
        "config_path": str(out / "train_config.json"),
        "returncode": None,
    }
    if dry_run:
        return res
    out.mkdir(parents=True, exist_ok=True)
    cfg = {
        "data_dir": str(Path(data_dir).resolve()),
        "out_dir": str(out),
        "model": model,
        "iters": n_iters,
        "epochs": epochs,
        "batch_size": batch_size,
        "num_layers": num_layers,
        "learning_rate": learning_rate,
        "max_seq_length": max_seq_length,
        "mask_prompt": mask_prompt,
        "grad_checkpoint": grad_checkpoint,
        "extra_args": list(extra_args),
        "n_train": info["n_train"],
        "n_valid": info["n_valid"],
        "data_manifest_sha256": info["manifest_sha256"],
        "mlx_lm_version": mlx_lm_version(),
        "command": cmd,
    }
    Path(res["config_path"]).write_text(json.dumps(cfg, indent=2))
    res["returncode"] = _run_streaming(cmd, out / "train.log")
    return res


def fuse_adapter(model: str, adapter_path: str | Path, out_path: str | Path, *, dry_run: bool = False) -> dict:
    """Fuse a trained adapter into the base model with ``mlx_lm fuse``."""
    cmd = [
        sys.executable, "-m", "mlx_lm", "fuse",
        "--model", model,
        "--adapter-path", str(adapter_path),
        "--save-path", str(out_path),
    ]  # fmt: skip
    res = {"command": cmd, "fused_path": str(out_path), "returncode": None}
    if dry_run:
        return res
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    res["returncode"] = subprocess.call(cmd)
    return res


def add_train_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--data", required=True, help="export dir with train.jsonl / valid.jsonl")
    ap.add_argument("--out", required=True, help="output dir (adapters/, train.log, train_config.json)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--iters", type=int, default=None, help="default: ceil(epochs * n_train / batch_size)")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--num-layers", type=int, default=16)
    ap.add_argument("--learning-rate", type=float, default=1e-5)
    ap.add_argument("--max-seq-length", type=int, default=4096)
    ap.add_argument("--no-mask-prompt", dest="mask_prompt", action="store_false")
    ap.add_argument("--no-grad-checkpoint", dest="grad_checkpoint", action="store_false")
    ap.add_argument("--dry-run", action="store_true", help="print the command without running it")
    ap.add_argument("extra", nargs="*", help="extra mlx_lm lora args (put after --)")


def run_train_args(a: argparse.Namespace) -> int:
    try:
        res = train_lora(
            a.data, a.out, model=a.model, iters=a.iters, epochs=a.epochs, batch_size=a.batch_size,
            num_layers=a.num_layers, learning_rate=a.learning_rate, max_seq_length=a.max_seq_length,
            mask_prompt=a.mask_prompt, grad_checkpoint=a.grad_checkpoint, dry_run=a.dry_run,
            extra_args=[x for x in a.extra if x != "--"],
        )  # fmt: skip
    except TrainError as e:
        print(f"error: {e}")
        return 2
    if a.dry_run:
        print(" ".join(res["command"]))
        return 0
    print(json.dumps({k: v for k, v in res.items() if k != "command"}, indent=2))
    return int(res["returncode"] != 0)
