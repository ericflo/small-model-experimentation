#!/usr/bin/env python3
"""Check the saved first run or rescore it in a prepared test environment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def verify_saved_metrics() -> None:
    report = ROOT / "reports" / "fidelity.json"
    saved = json.loads(report.read_text(encoding="utf-8"))
    gates, rows, metrics = saved["gates"], saved["rows"], saved["metrics"]
    valid = {task for task, gate in gates.items() if gate.get("valid")}
    if (len(valid), len(gates)) != (metrics["gates_valid"], metrics["gates_total"]):
        raise ValueError("gate counts differ from the saved metrics")
    if any(row["suite_valid"] != (row["task_id"] in valid) for row in rows):
        raise ValueError("candidate validity differs from task controls")

    for name, group in (("all", rows), ("valid_suites", [r for r in rows if r["suite_valid"]])):
        passed = [r["self_frac"] for r in group if r["hidden"]]
        failed = [r["self_frac"] for r in group if not r["hidden"]]
        wins = sum((a > b) + 0.5 * (a == b) for a in passed for b in failed)
        agreement = sum(r["self_pass"] == r["hidden"] for r in group) / len(group)
        actual = (len(group), round(agreement, 3), round(wins / (len(passed) * len(failed)), 4))
        expected = metrics[name]
        if actual != (expected["n"], expected["agreement"], expected["auroc_self_frac"]):
            raise ValueError(f"{name} disagrees with the saved metrics")
        print(f"{name}  n={actual[0]}  agreement={actual[1]}  AUROC={actual[2]}")
    if json.loads(report.with_suffix(".json.DONE").read_text()) != metrics["valid_suites"]:
        raise ValueError("the completion record differs from the saved report")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="check the saved report offline")
    mode.add_argument("--out", type=Path, help="rescore into a separate output file")
    args = parser.parse_args()
    if args.smoke:
        verify_saved_metrics()
        return 0
    if args.out.exists() or Path(str(args.out) + ".DONE").exists():
        parser.error("choose a new path for the rescore")
    scorer = ROOT / "scripts" / "run_fidelity.py"
    return subprocess.call([sys.executable, str(scorer), "--out", str(args.out)])


if __name__ == "__main__":
    sys.exit(main())
