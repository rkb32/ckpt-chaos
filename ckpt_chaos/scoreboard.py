"""`ckpt-chaos scoreboard`: one table of verdict counts across runs, for a README or a shared page.

Each run directory is judged again with the same rules as `ckpt-chaos run`, so the table is never out of step with a run.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .invariants import ResumeOutcome, classify

COLUMNS = ["PASS", "HARD_FAIL", "ENV_FAIL", "SILENT_DIVERGENCE", "LOST_WORK", "CONTROL_FAIL"]
VERSION_KEYS = ("torch", "transformers", "lightning", "keras", "h5py", "tensorstore")


def summarize(run_dir: Path, name: str | None = None) -> dict:
    counts: Counter = Counter()
    points, controls, controls_passed = 0, 0, 0
    for p in sorted(run_dir.glob("pt_*/result.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec.get("label", "").startswith("no crash"):
            controls += 1
            o = ResumeOutcome(**rec["outcome"])
            real = bool(o.raised) and o.raised != "ChildDied"
            if (rec.get("resume_timed_out") or rec.get("outcome_missing", o.raised == "ChildDied")) and not real:  # same rule as runner._judge
                counts["ENV_FAIL"] += 1
            elif rec.get("rc", 0) != 0:
                counts["CONTROL_FAIL"] += 1  # same rule as rejudge(): the fault-free run itself died
            elif classify(o) == "PASS":
                controls_passed += 1  # a control counts only when its resume passes too, not just exit code 0
            else:
                counts["CONTROL_FAIL"] += 1  # training exited 0 but its resume failed (same as runner._judge's pass rule)
            continue  # the control is not a crash point, so it is not counted in the points column
        points += 1
        o = ResumeOutcome(**rec["outcome"])
        real = bool(o.raised) and o.raised != "ChildDied"
        if (rec.get("resume_timed_out") or rec.get("outcome_missing", o.raised == "ChildDied")) and not real:  # same rule as runner._judge
            counts["ENV_FAIL"] += 1
            continue
        counts[classify(o)] += 1
    versions: dict = {}
    meta: dict = {}
    for f in (run_dir / "bench_meta.json", run_dir / "meta.json"):  # bench writes bench_meta.json (repro reads meta.json)
        if f.exists():
            meta = json.loads(f.read_text(encoding="utf-8"))
            break
    versions = meta.get("versions", {})
    return {"name": name or run_dir.name, "points": points, "counts": counts, "versions": versions,
            "controls": f"{controls_passed}/{controls}" if controls else "-",
            "os": meta.get("platform", "-"), "fs": meta.get("fs", "-")}


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def markdown(rows: list[dict]) -> str:
    head = ["Target", "Crash points", "Controls passed", "OS", "FS"] + COLUMNS + ["Versions"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        ver = ", ".join(f"{k} {r['versions'][k]}" for k in VERSION_KEYS if k in r["versions"]) or "-"
        cells = [_cell(r["name"]), str(r["points"]), r["controls"], _cell(r["os"]), _cell(r["fs"])] \
            + [str(r["counts"].get(c, 0)) for c in COLUMNS] + [_cell(ver)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
