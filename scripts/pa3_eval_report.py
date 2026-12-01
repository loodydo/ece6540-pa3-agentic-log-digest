"""One line per case from an evalkit run of the two-agent path, then totals.

    python scripts/pa3_eval_report.py eval/runs/<timestamp> [--traces eval/traces_pa3]

Reads the run folder evalkit wrote (cases/<id>.json: the case, stdout, the check results) and
the complete stage traces eval/run_case_pa3.py wrote (<traces>/<window stem>.jsonl). If a trace
file is missing, the tail of stderr that evalkit kept is used instead. It only reads results;
run it after the evaluation.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_trace(traces: Path, stem: str, stderr: str) -> list:
    path = traces / f"{stem}.jsonl"
    text = path.read_text(encoding="utf-8") if path.exists() else (stderr or "")
    out = []
    for line in text.splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict) and "stage" in rec:
            out.append(rec)
    return out


def describe(case_file: Path, traces: Path) -> dict:
    data = json.loads(case_file.read_text(encoding="utf-8"))
    case, result, checks = data["case"], data["result"], data["checks"]
    shape = result.get("error") is None and all(c["ok"] for c in checks if c["level"] == "shape")
    meaning = shape and all(c["ok"] for c in checks)
    try:
        digest = json.loads(result.get("stdout") or "")
    except ValueError:
        digest = {}
    stem = Path(case["input"]).stem if isinstance(case.get("input"), str) else case["id"]
    trace = [r for r in load_trace(traces, stem, result.get("stderr", "")) if r.get("win") not in ("STARTUP", "CANARY")]
    stage = {r["stage"]: r for r in trace}
    ev, pr = stage.get("evidence", {}), stage.get("procedure", {})
    tools = [c for s in ("represent", "procedure") for c in stage.get(s, {}).get("tool_calls", [])]
    tokens = [x for x in (ev.get("tokens"), pr.get("tokens")) if isinstance(x, int)]
    expect = case.get("expect") if isinstance(case.get("expect"), dict) else {}
    want = expect.get("procedure", expect.get("proc"))
    searches = [c for c in pr.get("tool_calls", []) if c["name"] == "search_procedures"]
    ranks = None if not isinstance(want, str) else [
        str(c["returned"].index(want) + 1) if c.get("returned") and want in c["returned"] else "-" for c in searches]
    return {
        "id": case["id"], "tags": case.get("tags", []), "shape": shape, "meaning": meaning,
        "failed": [f"{c['type']}: {c['msg']}" for c in checks if not c["ok"]] + ([result["error"]] if result.get("error") else []),
        # the failed checks by name (evalkit keeps the case's checks and their results in the same order)
        "failed_fns": [k.get("fn", k["type"]) for c, k in zip(checks, case.get("checks", [])) if not c["ok"]],
        "conf": digest.get("conf"), "proc": digest.get("proc"), "why": digest.get("why", []),
        "cited": [e["id"] for e in digest.get("evidence", [])] or (json.loads(ev["answer"]).get("evidence")
                                                                   if ev.get("answer", "").startswith("{") else None),
        "evidence": {"tokens": ev.get("tokens"), "s": round(ev["ms"] / 1e3, 1) if "ms" in ev else None},
        "procedure": {"tokens": pr.get("tokens"), "s": round(pr["ms"] / 1e3, 1) if "ms" in pr else None,
                      "rounds": pr.get("rounds")},
        "tools": [f"{c['name']}({json.dumps(c['arguments'], separators=(',', ':'))}) -> "
                  f"{','.join(map(str, c['returned'])) if c.get('returned') is not None else ('no answer' if not c['ok'] else '?')}"
                  for c in tools],
        "tokens_event": stage["budget"]["generated"] if stage.get("budget", {}).get("model_calls") else (
            sum(tokens) if tokens else None),
        "forced": stage.get("budget", {}).get("forced_calls"), "seconds": result.get("latency_s"),
        "model_calls": stage.get("budget", {}).get("model_calls"), "expected": want, "ranks": ranks,
        "errors": {r["stage"]: r["error"] for r in trace if "error" in r},
        "run": {k: v for k, v in stage.get("run", {}).items() if k in ("seed", "design", "server_command")},
    }


def rate(k: int, n: int) -> str:
    return f"{k}/{n}"


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", type=Path, help="evalkit run folder (eval/runs/<timestamp>)")
    ap.add_argument("--traces", type=Path, default=ROOT / "eval" / "traces_pa3")
    a = ap.parse_args(argv)
    rows = [describe(f, a.traces) for f in sorted((a.run / "cases").glob("*.json"))]
    if not rows:
        print("no cases in", a.run)
        return 1
    for r in rows:
        print(f"{r['id']} [{','.join(r['tags'])}] shape {'pass' if r['shape'] else 'FAIL'}, "
              f"meaning {'pass' if r['meaning'] else 'FAIL'}"
              + (f"; failed: {' | '.join(r['failed'])}" if r["failed"] else "")
              + f"; conf {r['conf']}, proc {r['proc']}"
              + (f", fallback {','.join(r['why'])}" if r["why"] else "")
              + f"; cited {','.join(r['cited']) if r['cited'] else '-'}"
              + f"; evidence {r['evidence']['tokens']} tok {r['evidence']['s']} s"
              + f"; procedure {r['procedure']['tokens']} tok {r['procedure']['s']} s"
              + f"; tools: {' ; '.join(r['tools']) if r['tools'] else '-'}"
              + (f"; model calls {r['model_calls']}, generated {r['tokens_event']} tok, forced answers {r['forced']}"
                 if r["forced"] is not None else "")
              + (f"; rank of the expected procedure ({r['expected']}) in the Procedure agent's searches: "
                 f"{' '.join(r['ranks']) if r['ranks'] else 'no search'}" if r["ranks"] is not None else
                 "; the case names no expected procedure")
              + f"; total {r['seconds']} s"
              + (f"; stage errors {r['errors']}" if r["errors"] else ""))
    n = len(rows)
    print()
    print("shape pass  ", rate(sum(r["shape"] for r in rows), n))
    print("meaning pass", rate(sum(r["meaning"] for r in rows), n))
    for tag in sorted({t for r in rows for t in r["tags"]}):
        sub = [r for r in rows if tag in r["tags"]]
        print(f"  tag {tag}: meaning pass {rate(sum(r['meaning'] for r in sub), len(sub))}")
    tok = [r["tokens_event"] for r in rows if r["tokens_event"] is not None]
    sec = [r["seconds"] for r in rows if r["seconds"] is not None]
    if tok:
        print(f"generated tokens per event with a model call ({len(tok)} events): median {int(st.median(tok))}, max {max(tok)}")
    if sec:
        print(f"seconds per event ({len(sec)} events, start-up self-test included): median {st.median(sec):.1f}, max {max(sec):.1f}")
    forced = [r for r in rows if r["forced"]]
    print(f"events with a forced answer: {len(forced)}/{n}" + (f" ({', '.join(r['id'] for r in forced)})" if forced else ""))
    runs = sorted({json.dumps(r["run"], sort_keys=True) for r in rows if r["run"]})
    for text in runs:                       # one line when every case ran on the same design, seed and server
        run = json.loads(text)
        d = run.get("design") or {}
        print(f"run: seed {run.get('seed')}, design {d.get('tag')} (commit {d.get('commit')}, pipeline equals the tag: "
              f"{d.get('pipeline_equals_tag')}), model server: {run.get('server_command') or 'none (stand-in)'}")
    if len(runs) > 1:
        print(f"NOTE: the cases of this run do not share one design, seed and server ({len(runs)} different)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
