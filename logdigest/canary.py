"""Tiered startup self-test (canary).

The Part 2 / Evaluation Set canary was one all-or-nothing question; 2B/4B/9B failed it and the whole
model was switched off. This version tests each ROLE separately and enables only what passes:

  triage canary  fails            -> mode "off"     (raw lines only, as before)
  triage passes, full-context fails -> mode "scoped" (code converts units + checks limits; model words it)
  both pass                         -> mode "full"

Canary windows are NOT in the eval suite (no train/test leakage)."""
from __future__ import annotations

from .agents import ContextAgent, TriageAgent
from .pipeline import run_case

CANARIES = [
    {"id": "C1", "channel": "EPS_BUS_V",
     "lines": ["2026-10-01T00:00:00Z EPS_BUS_V=28.0 unit=V", "2026-10-01T00:00:01Z OBC_CPU_LOAD=30 unit=percent",
               "2026-10-01T00:00:02Z EPS_BUS_V=21.0 unit=V"]},
    {"id": "C2", "channel": "OBC_CPU_LOAD",
     "lines": ["2026-10-01T01:00:00Z EPS_BUS_V=28.1 unit=V", "2026-10-01T01:00:01Z OBC_CPU_LOAD=60 unit=percent",
               "2026-10-01T01:00:11Z OBC_CPU_LOAD=99 unit=percent"]},
    {"id": "C3", "channel": "TCS_RAD1_T",   # needs F -> C conversion: 158 F = 70 C (RED)
     "lines": ["2026-10-01T02:00:00Z EPS_BUS_V=28.0 unit=V", "2026-10-01T02:00:01Z TCS_RAD1_T=140.0 unit=F fw=2.3",
               "2026-10-01T02:00:02Z TCS_RAD1_T=158.0 unit=F fw=2.3"]},
]


def run_canary(triage: TriageAgent, context: ContextAgent) -> dict:
    res = {}
    for c in CANARIES:
        full = run_case(c["id"], c["lines"], triage, context, mode="full")
        triage_ok = (full.get("channel") or "") == c["channel"] and not str(full.get("reason") or "").startswith(
            ("TRIAGE", "HANDOFF"))
        res[c["id"]] = {"triage_ok": triage_ok, "full_ok": full["mode"] == "digest" and triage_ok,
                        "reason": full.get("reason")}
    triage_pass = sum(r["triage_ok"] for r in res.values()) >= 2      # 2 of 3
    full_pass = all(r["full_ok"] for r in res.values())               # all 3, incl. unit conversion
    mode = "full" if triage_pass and full_pass else "scoped" if triage_pass else "off"
    return {"mode": mode, "triage_pass": triage_pass, "full_pass": full_pass, "cases": res}
