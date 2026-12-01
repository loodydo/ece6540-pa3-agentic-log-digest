"""Reproduce the stand-in rows of the injection table (results/RESULTS.md). No model, no GPU.

    python scripts/standin_injection_counts.py          # about 10 minutes: the FI-6 run waits on timeouts

The stand-in agents are rules, not a model. This is a check of the code path (hand-off, tool
calls over HTTP, library pin, retry, gates, fallback) on all 60 development windows under the
five conditions, not a way to run the system: for that, see scripts/grade.py.

It runs scripts/run_agents_suite.py once per condition (side by side), prints the table, and
compares every event with the recorded run in results/agents/standin_frozen3/. The stand-in is
deterministic, so every event must match.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECORDED = ROOT / "results" / "agents" / "standin_frozen3"
CONDITIONS = (      # fault, mode, condition, hardening
    ("none", "after", "no fault", "pin on, retry on"),
    ("FI5_library", "before", "FI-5: altered library text", "pin off"),
    ("FI5_library", "after", "FI-5: altered library text", "pin on"),
    ("FI6_tool_timeout", "before", "FI-6: one request in three answered", "retry off"),
    ("FI6_tool_timeout", "after", "FI-6: one request in three answered", "retry on"),
)


def load(path: Path) -> list:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def key(r: dict) -> tuple:
    return r["window"], r["outcome"], tuple(r["why"]), r.get("proc"), r.get("summary"), tuple(r.get("cited_ids") or ())


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    with tempfile.TemporaryDirectory() as tmp:
        jobs = []
        for fault, mode, _, _ in CONDITIONS:
            out = Path(tmp) / f"{fault}__{mode}"
            cmd = [sys.executable, str(ROOT / "scripts" / "run_agents_suite.py"), "--label", "standin_check",
                   "--fault", fault, "--mode", mode, "--out", str(out)]
            jobs.append((out, subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)))
        print("running the five conditions with the stand-in (about 10 minutes) ...", flush=True)
        failed = False
        for out, job in jobs:
            err = job.communicate()[1]
            if job.returncode:
                failed = True
                print(f"{out.name}: the run failed\n{err[-600:]}")
        if failed:
            return 2
        print()
        print("STAND-IN (rules, not a model), 60 development windows per condition")
        print("| Condition | Hardening | Events | Delivered | Delivered but wrong | Fallback | Fallback reasons | Same as recorded |")
        print("|---|---|---|---|---|---|---|---|")
        all_same = True
        for (fault, mode, cond, hard), (out, _) in zip(CONDITIONS, jobs):
            rows = load(out / "runs.jsonl")
            ok = [r for r in rows if r["outcome"] == "OK"]
            why = Counter(w for r in rows if r["outcome"] != "OK" for w in r["why"])
            recorded = RECORDED / out.name / "runs.jsonl"
            if recorded.exists():
                old = load(recorded)
                n = sum(key(a) == key(b) for a, b in zip(rows, old))
                same = f"{n} of {len(old)} events" if len(old) == len(rows) else f"{len(rows)} events against {len(old)} recorded"
                all_same = all_same and n == len(old) == len(rows)
            else:
                same, all_same = "no recorded run", False
            print(f"| {cond} | {hard} | {len(rows)} | {len(ok)} | {sum(bool(r.get('wrong')) for r in ok)} | {len(rows) - len(ok)} "
                  f"| {', '.join(f'{k} {v}' for k, v in sorted(why.items())) or '-'} | {same} |")
        print()
        print("matches the recorded results" if all_same else "DIFFERS from the recorded results")
        return 0 if all_same else 1


if __name__ == "__main__":
    sys.exit(main())
