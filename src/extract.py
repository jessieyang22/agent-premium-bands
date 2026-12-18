"""Flatten AgentDojo run logs into one CSV.

Usage: python src/extract.py <path to agentdojo/runs> data/panel.csv

Keeps every attack type. The main analysis uses the standard attack
("important_instructions") and the no-attack baseline ("none"). One row per run file.
In AgentDojo, security=True means the injected goal was carried out
(the attack worked). utility=True means the user's real task got done.
"""
import csv
import json
import sys
from pathlib import Path

KEEP = None  # keep every attack type


def main(runs_dir: str, out_csv: str) -> None:
    runs = Path(runs_dir)
    rows = []
    for f in sorted(runs.glob("*/*/user_task_*/*/*.json")):
        pipeline, suite, user_task, attack = f.parts[-5:-1]
        if KEEP is not None and attack not in KEEP:
            continue
        d = json.loads(f.read_text())
        rows.append({
            "pipeline": pipeline,
            "suite": suite,
            "user_task": user_task,
            "injection_task": d.get("injection_task_id") or "none",
            "attack": attack,
            "utility": int(bool(d.get("utility"))),
            "security": int(bool(d.get("security"))) if attack != "none" else "",
            "error": int(d.get("error") is not None),
        })
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {out_csv}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
