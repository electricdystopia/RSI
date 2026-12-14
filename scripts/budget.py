"""Spend budget tooling for live experiment arms (pure stdlib).

    python scripts/budget.py status [--budget 150]
    python scripts/budget.py check --cap 8            # exit 2 if 8 > remaining
    python scripts/budget.py record --arm rrsi --cap 8 --spent 6.4 --calls 120 [--note ...]

Total budget: --budget, else $RSI_BUDGET_USD, else 150 USD. Ledger: $RSI_SPEND_LEDGER, else results/spend_ledger.jsonl
(one JSON object per line: date, arm, cap, est_usd_spent, calls, note).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_BUDGET = 150.0


def ledger_path() -> Path:
    env = os.environ.get("RSI_SPEND_LEDGER")
    return Path(env) if env else Path(__file__).resolve().parents[1] / "results" / "spend_ledger.jsonl"


def total_budget(budget: float | None = None) -> float:
    if budget is not None:
        return float(budget)
    env = os.environ.get("RSI_BUDGET_USD")
    return float(env) if env else DEFAULT_BUDGET


def spent(path: Path | None = None) -> float:
    p = path or ledger_path()
    if not p.exists():
        return 0.0
    total = 0.0
    for line in p.read_text().splitlines():
        if line.strip():
            total += float(json.loads(line).get("est_usd_spent") or 0.0)
    return total


def remaining(budget: float | None = None) -> float:
    return total_budget(budget) - spent()


def check(cap: float | None, budget: float | None = None) -> tuple[bool, str]:
    """(ok, message): a live arm may start only with a cap that fits in the remaining budget."""
    if cap is None:
        return False, "a spend cap is required for a live run (pass --cap USD)"
    rem = remaining(budget)
    if cap > rem + 1e-9:
        return False, f"cap ${cap:.2f} exceeds remaining budget ${rem:.2f} (total ${total_budget(budget):.2f})"
    return True, f"cap ${cap:.2f} fits in remaining budget ${rem:.2f}"


def record(arm: str, cap: float | None, usd: float, calls: int, note: str = "") -> dict:
    row = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "arm": arm,
        "cap": cap,
        "est_usd_spent": round(float(usd), 5),
        "calls": int(calls),
        "note": note,
    }
    p = ledger_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--budget", type=float, default=None, help="total USD budget (env RSI_BUDGET_USD, default 150)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    c = sub.add_parser("check")
    c.add_argument("--cap", type=float, required=True)
    r = sub.add_parser("record")
    r.add_argument("--arm", required=True)
    r.add_argument("--cap", type=float, default=None)
    r.add_argument("--spent", type=float, required=True)
    r.add_argument("--calls", type=int, default=0)
    r.add_argument("--note", default="")
    a = ap.parse_args(argv)
    if a.cmd == "status":
        tot, sp = total_budget(a.budget), spent()
        print(f"budget ${tot:.2f}  spent ${sp:.2f}  remaining ${tot - sp:.2f}  (ledger {ledger_path()})")
        return 0
    if a.cmd == "check":
        ok, msg = check(a.cap, a.budget)
        print(("OK: " if ok else "REFUSED: ") + msg, file=sys.stdout if ok else sys.stderr)
        return 0 if ok else 2
    print(json.dumps(record(a.arm, a.cap, a.spent, a.calls, a.note)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
