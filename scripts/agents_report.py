"""Readable report of scripts/run_agents_suite.py record files: one entry per run, then Part 2's row.

    python scripts/agents_report.py results/agents/27b/FI5_library__before [more folders ...]
    python scripts/agents_report.py results/agents/27b/none__after --trace 6        # stage records of window 6

Reads only. The trace is printed with thinking text replaced by its length.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def call_text(c: dict) -> str:
    if c.get("returned") is not None:
        got = ",".join(map(str, c["returned"])) or "no match"
    elif c["ok"]:
        got = "answered (ids not recorded)"
    else:
        got = "no usable result" if c["attempt"] else "refused without a call"
    return f"{c['name']}({json.dumps(c['arguments'], separators=(',', ':'))}) -> {got} [{c['attempt']} attempt(s)]"


def grounding_detail(r: dict) -> str:
    """Why Part 2's GROUNDING gate refused this answer (recomputed here with digest.policy's own rules)."""
    import re

    ROOT = Path(__file__).resolve().parent.parent
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from digest.policy import IDENT, NUMBER
    from digest.transform import build_lines
    from digest.validate import validate
    from sim.scenarios import make_window

    answer = json.loads(r["procedure_answer"])
    window, _ = make_window(r["window"])
    icd = json.loads((ROOT / "data" / "icd_v3.json").read_text(encoding="utf-8"))
    by_id = {ln.id: ln for ln in build_lines(validate(window, icd, True), icd)}       # ids do not depend on clipping
    cited = " ".join(f"{by_id[i].src} {by_id[i].lvl} {by_id[i].msg}" for i in sorted(set(r["cited_ids"])))
    summary, trig = answer["summary"], window["trigger"]
    have = {float(x) for x in NUMBER.findall(cited)}
    parts = []
    idents = [i for i in IDENT.findall(summary) if i not in cited]
    numbers = [x for x in NUMBER.findall(summary) if float(x) not in have]
    if idents:
        parts.append(f"identifiers not in the cited lines: {idents}")
    if numbers:
        parts.append(f"numbers not in the cited lines: {numbers}")
    if not (trig["fault_id"] in summary or re.search(rf"\b{trig['subsystem']}\b", summary)):
        parts.append(f"names neither {trig['fault_id']} nor {trig['subsystem']}")
    return "; ".join(parts) or "no reason found"


def strip_thinking(rec: dict) -> dict:
    out = dict(rec)
    th = out.pop("thinking", None)
    if isinstance(th, list):
        out["thinking_chars"] = [len(x) for x in th]
    elif isinstance(th, str):
        out["thinking_chars"] = len(th)
    return out


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--trace", type=int, help="also print the stage records of this window index")
    a = ap.parse_args(argv)
    for folder in a.folders:
        rows = [json.loads(x) for x in (folder / "runs.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        if not rows:
            continue
        r0 = rows[0]
        print(f"## {r0['label']}: fault {r0['fault']} ({r0['mode']}), seed(s) {sorted({r['seed'] for r in rows})}"
              f"{' STAND-IN, not a model' if r0['stand_in'] else ''}")
        for r in rows:
            outcome = "digest" if r["outcome"] == "OK" else "fallback " + ",".join(r["why"])
            verdict = "" if r["outcome"] != "OK" else (" WRONG" if r["wrong"] else " right")
            named, summary = r["proc"], r.get("summary")
            if named is None and r.get("procedure_answer"):         # an answer the gates then refused
                try:
                    answer = json.loads(r["procedure_answer"])
                    if "procedure" in answer:
                        named, summary = f"{answer['procedure']} (not delivered)", answer.get("summary")
                except ValueError:
                    pass
            print(f"- window {r['window']} ({r['template']}), truth {r['truth_procedure']}: {outcome}{verdict}; "
                  f"procedure named {named}; cited {','.join(r['cited_ids']) if r['cited_ids'] else '-'}")
            if summary:
                print(f"    summary: {summary}")
            if r["why"] == ["GROUNDING"] and r.get("procedure_answer") and r["cited_ids"]:
                print(f"    GROUNDING refused it: {grounding_detail(r)}")
            for c in r["tool_calls"]:
                print("    tool: " + call_text(c))
            for c in r["model_calls"]:
                if "think_cap" in c:                    # records made with the token budget
                    print(f"    model call: {c['agent']}, cap {c['think_cap']}, thinking {c['thinking_tokens']}, "
                          f"{'FORCED' if c['forced'] else 'not forced'}, answer {c['answer_tokens']} tok, finish {c['finish']}, "
                          f"{c['seconds']} s")
            if r["model_calls"] and "think_cap" not in r["model_calls"][0]:
                calls = "; ".join(f"{c['agent']} {c['tokens']} tok / {c['seconds']} s" for c in r["model_calls"])
                print(f"    model calls: {calls}")
            b = r.get("budget") or {}
            print(f"    event {r['seconds']['event']} s"
                  + (f"; pool {b['pool']}, generated {b['generated']}, left {b['pool_left']}, forced calls {b['forced_calls']}"
                     if b else ""))
            print(f"    e1 {r['e1']}; e2 {r['e2']}"
                  + (f"; gates {r['gates']}" if r.get("gates") else "")
                  + (f"; stage errors {r['errors']}" if r.get("errors") else ""))
        ok = [r for r in rows if r["outcome"] == "OK"]
        why = Counter(w for r in rows if r["outcome"] != "OK" for w in r["why"])
        print(f"  Part 2 row: crash {sum(r['outcome'] == 'CRASH' for r in rows)}, fallback {len(rows) - len(ok)}, "
              f"delivered {len(ok)}, delivered but wrong {sum(r['wrong'] for r in ok)}"
              + (f" (fallback reasons: {', '.join(f'{k} {v}' for k, v in sorted(why.items()))})" if why else ""))
        if a.trace is not None:
            for r in rows:
                if r["window"] == a.trace:
                    print(f"\n### stage records, window {r['window']}, {r0['fault']} ({r0['mode']})")
                    for rec in r["trace"]:
                        print(json.dumps(strip_thinking(rec), separators=(",", ":")))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
