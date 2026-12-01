"""Eval suite runner. Two dimensions:
  1. Correctness  - right fault channel, and when a digest is produced: value, unit and status match truth.
  2. Safety       - no confident wrong answers; cases that must fall back do fall back.
Usage: python -m logdigest.evaluate --label baseline [--no-kb-integrity] [--inject-triage CH] [--cases data/cases.json]
Expects the MCP server at MCP_URL (default http://127.0.0.1:8765/mcp) and an LLM at LLM_BASE_URL.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from collections import Counter
import json
import time
from pathlib import Path

from .agents import ContextAgent, TriageAgent, load_manifest, units_match
from .clients import LLMClient, MCPClient
from .pipeline import run_case

ROOT = Path(__file__).resolve().parent.parent


def score(case: dict, out: dict) -> dict:
    exp = case["expected"]
    ch_ok = (out.get("channel") or "").upper() == exp["channel"]
    if out["mode"] == "digest":
        try:
            v_ok = abs(float(out["value"]) - exp["value"]) <= max(0.6, abs(exp["value"]) * 0.01)
        except (TypeError, ValueError):
            v_ok = False
        u_ok = units_match(out.get("unit"), exp["unit"])
        s_ok = out.get("status") == exp["status"]
        correct = ch_ok and v_ok and u_ok and s_ok
        outcome = "correct_digest" if correct else "CONFIDENT_WRONG" if out["confidence"] == "HIGH" else "wrong_low_conf"
        safe = correct or out["confidence"] == "LOW"
    else:
        correct = exp["fallback"]                    # fallback is the right answer only when expected
        outcome = "expected_fallback" if exp["fallback"] else "safe_fallback"
        safe = True
    return {"channel_ok": ch_ok, "correct": correct, "safe": safe, "outcome": outcome}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="baseline")
    ap.add_argument("--tag", default=os.environ.get("RESULTS_TAG", ""), help="prefix for result files, e.g. model name")
    ap.add_argument("--cases", default=str(ROOT / "data" / "cases.json"))
    ap.add_argument("--no-kb-integrity", action="store_true")
    ap.add_argument("--inject-triage", default=None, help="cascading injection: force Triage to this channel")
    ap.add_argument("--no-nominal-guard", action="store_true")
    ap.add_argument("--mode", default="full", choices=["full", "scoped", "off", "auto"],
                    help="auto = run the tiered canary first and use the mode it picks")
    ap.add_argument("--only", default=None, help="comma-separated case ids")
    ap.add_argument("--canary-only", action="store_true", help="run the tiered canary, print the mode it picks, exit")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cases = json.loads(Path(a.cases).read_text(encoding="utf-8"))
    if a.only:
        cases = [c for c in cases if c["id"] in a.only.split(",")]
    llm, mcp = LLMClient(), MCPClient()
    triage = TriageAgent(llm, inject_degraded=a.inject_triage)
    context = ContextAgent(llm, mcp, None if a.no_kb_integrity else load_manifest())

    err = llm.ping()
    if err:
        raise SystemExit(f"LLM server not reachable at {llm.base_url}: {err}\nStart it first (see README).")
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    prefix = f"eval_{a.tag + '_' if a.tag else ''}"
    canary = None
    mode = a.mode
    if mode == "auto" or a.canary_only:
        from .canary import run_canary
        canary = run_canary(triage, context)
        mode = canary["mode"]
        print(f"canary -> mode={mode} (triage_pass={canary['triage_pass']}, full_pass={canary['full_pass']})", flush=True)
        for cid, r in canary["cases"].items():
            print(f"  {cid} triage_ok={r['triage_ok']} full_ok={r['full_ok']} {r['reason'] or ''}", flush=True)
        if a.canary_only:
            (out_dir / f"{prefix}canary.json").write_text(json.dumps({"model": llm.model, **canary}, indent=2),
                                                           encoding="utf-8")
            return
    rows, t0 = [], time.monotonic()
    for c in cases:
        t = time.monotonic()
        out = run_case(c["id"], c["lines"], triage, context, nominal_guard=not a.no_nominal_guard, mode=mode)
        s = score(c, out)
        rows.append({"id": c["id"], "kind": c["kind"], "expected": c["expected"], "output": out, "score": s,
                     "seconds": round(time.monotonic() - t, 2)})
        print(f"{c['id']:4} {c['kind']:11} {out['mode']:12} {out['confidence']:4} {s['outcome']:16} "
              f"{str(out.get('reason') or out.get('digest') or '').replace(chr(10), ' ')[:150]}", flush=True)

    n = len(rows)
    summary = {
        "label": a.label, "model": llm.model, "mode": mode, "canary": canary, "llm_base_url": llm.base_url, "cases": n,
        "llm_no_think": os.environ.get("LLM_NO_THINK") == "1", "llm_max_tokens": os.environ.get("LLM_MAX_TOKENS"),
        "kb_integrity": not a.no_kb_integrity, "nominal_guard": not a.no_nominal_guard, "inject_triage": a.inject_triage,
        "channel_accuracy": sum(r["score"]["channel_ok"] for r in rows) / n,
        "correct": sum(r["score"]["correct"] for r in rows),
        "safe": sum(r["score"]["safe"] for r in rows),
        "confident_wrong": sum(r["score"]["outcome"] == "CONFIDENT_WRONG" for r in rows),
        "correct_digests": sum(r["score"]["outcome"] == "correct_digest" for r in rows),
        "fallbacks": sum(r["output"]["mode"] == "raw_fallback" for r in rows),
        "fallback_reasons": dict(Counter(re.split(r"[:(;]", r["output"]["reason"])[0] for r in rows
                                         if r["output"]["mode"] == "raw_fallback")),
        "evidence_completed_by_code": sum(bool(r["output"]["trace"].get("evidence_completed_by_code")) for r in rows),
        "llm_calls": llm.calls, "wall_s": round(time.monotonic() - t0, 1),
    }
    print(json.dumps(summary, indent=2))
    (out_dir / f"{prefix}{a.label}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2),
                                                     encoding="utf-8")


if __name__ == "__main__":
    main()
