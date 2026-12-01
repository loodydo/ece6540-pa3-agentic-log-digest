"""Orchestrator: Triage -> handoff -> Context (MCP retrieval) -> Verifier -> digest or raw-line fallback.

Every failure path ends in the same safe output: the raw evidence lines, confidence LOW and a reason code.
"""
from __future__ import annotations

import json
import re
import time

from .agents import (ContextAgent, TriageAgent, expected_facts, normalize_channel, number_lines, parse_line,
                     verify)
from .clients import CircuitOpen, TransientError


def raw_fallback(case_id: str, lines: list[str], reason: str, trace: dict, channel: str | None = None) -> dict:
    keep = [ln for ln in lines if channel and channel in ln] or lines
    return {"case_id": case_id, "mode": "raw_fallback", "confidence": "LOW", "reason": reason,
            "channel": channel, "digest": None, "raw_lines": keep[:8], "trace": trace}


def resolve_evidence(raw, numbered: dict[str, str], channel: str) -> tuple[list[str], bool]:
    """Handoff contract C2. Evidence is COPIED BY CODE from line IDs, never retyped by the model.
    Only lines that are readings of the fault channel survive (so OPS notes and other free text never
    cross the handoff), and code always adds the channel's latest reading if the model left it out."""
    ids: list[str] = []
    for x in raw if isinstance(raw, list) else [raw]:
        m = re.search(r"\d+", str(x))
        lid = f"L{int(m.group(0))}" if m else ""
        if lid in numbered and lid not in ids:
            ids.append(lid)
    readings = [lid for lid, ln in numbered.items()
                if (p := parse_line(ln)) and p["channel"] == channel and p["value"] is not None]
    ids = [i for i in ids if i in readings]
    completed = bool(readings) and readings[-1] not in ids
    if completed:
        ids.append(readings[-1])
    ids.sort(key=lambda i: int(i[1:]))
    return [numbered[i] for i in ids], completed


def run_case(case_id: str, lines: list[str], triage: TriageAgent, context: ContextAgent,
             nominal_guard: bool = True, mode: str = "full") -> dict:
    """mode: full (model does conversion + limits), scoped (code does them, model words the digest),
    off (model disabled by the startup canary: raw lines only)."""
    trace: dict = {"steps": []}
    try:
        return _run_case(case_id, lines, triage, context, nominal_guard, mode, trace)
    except Exception as e:   # noqa: BLE001  last line of defence: an unexpected model output shape never crashes a run
        return raw_fallback(case_id, lines, f"PIPELINE_ERROR:{type(e).__name__}", trace)


def _run_case(case_id, lines, triage, context, nominal_guard, mode, trace) -> dict:
    t0 = time.monotonic()
    numbered = number_lines(lines)
    context.mcp.log = []
    trace["mode"] = mode
    if mode == "off":
        return raw_fallback(case_id, lines, "MODEL_DISABLED_BY_CANARY", trace)

    # ---- Agent 1: Triage
    try:
        tri = triage.run(numbered)
    except (ValueError, TransientError) as e:
        return raw_fallback(case_id, lines, f"TRIAGE_FAILED:{e}", trace)
    trace["steps"].append({"agent": "triage", "output": tri})
    channel = normalize_channel(tri.get("channel"))
    ev_lines, completed = resolve_evidence(tri.get("evidence", []), numbered, channel)
    trace["evidence_completed_by_code"] = completed
    if not channel or not ev_lines:
        return raw_fallback(case_id, lines, "HANDOFF_INVALID(no channel or no readings of it in the window)", trace)
    if str(tri.get("confidence", "")).upper() == "LOW":
        return raw_fallback(case_id, lines, "TRIAGE_LOW_CONFIDENCE", trace, channel)
    handoff = {"case_id": case_id, "channel": channel, "evidence_lines": ev_lines,
               "observation": str(tri.get("observation", ""))[:160]}
    trace["handoff"] = handoff

    # ---- Agent 2: Context (plan -> MCP retrieval -> write)
    try:
        calls = context.plan(handoff)
        trace["steps"].append({"agent": "context.plan", "tool_calls": calls})
        chunk, notes = context.retrieve(calls, channel)
    except CircuitOpen:
        trace["tool_log"] = context.mcp.log
        return raw_fallback(case_id, lines, "DICTIONARY_CIRCUIT_OPEN", trace, channel)
    except TransientError as e:
        trace["tool_log"] = context.mcp.log
        return raw_fallback(case_id, lines, f"DICTIONARY_UNAVAILABLE({e})", trace, channel)
    except ValueError as e:
        return raw_fallback(case_id, lines, f"CONTEXT_PLAN_FAILED:{e}", trace, channel)
    trace["tool_log"] = context.mcp.log
    if chunk is None:
        return raw_fallback(case_id, lines, "NO_DICTIONARY_ENTRY;" + ";".join(notes), trace, channel)
    if not context.check_integrity(channel, chunk):
        return raw_fallback(case_id, lines, "DICTIONARY_INTEGRITY_FAILED", trace, channel)
    try:
        if mode == "scoped":
            facts = expected_facts(handoff, chunk, lines)
            if isinstance(facts, str):
                return raw_fallback(case_id, lines, "VERIFIER:" + facts, trace, channel)
            draft = context.write_scoped(handoff, chunk, facts)
        else:
            draft = context.write(handoff, chunk)
    except (ValueError, TransientError) as e:
        return raw_fallback(case_id, lines, f"CONTEXT_WRITE_FAILED:{e}", trace, channel)
    trace["steps"].append({"agent": "context.write", "output": draft})

    # ---- Verifier (code)
    problems = verify(handoff, chunk, draft, lines)
    trace["verifier"] = problems or "pass"
    if problems:
        return raw_fallback(case_id, lines, "VERIFIER:" + ";".join(problems), trace, channel)
    # Cross-agent consistency: the pipeline only runs on a fault trigger, so a NOMINAL digest means
    # Triage and Context disagree about whether there is a fault. Do not emit it with confidence.
    if nominal_guard and str(draft.get("status", "")).upper() == "NOMINAL":
        return raw_fallback(case_id, lines, "NO_FAULT_CONFIRMED(triage channel is nominal)", trace, channel)
    conf = "LOW" if str(draft.get("confidence", "")).upper() == "LOW" else "HIGH"
    trace["ms"] = round((time.monotonic() - t0) * 1000)
    return {"case_id": case_id, "mode": "digest", "confidence": conf, "reason": None, "channel": channel,
            "value": draft.get("value"), "unit": draft.get("unit"), "status": str(draft.get("status")).upper(),
            "digest": str(draft.get("digest")), "evidence_lines": ev_lines, "trace": trace}


def main():
    import argparse
    from .agents import load_manifest
    from .clients import LLMClient, MCPClient

    ap = argparse.ArgumentParser(description="Digest one log window file (one line per telemetry line).")
    ap.add_argument("window", help="text file with log lines, or '-' for stdin")
    ap.add_argument("--no-kb-integrity", action="store_true")
    a = ap.parse_args()
    import sys
    text = sys.stdin.read() if a.window == "-" else open(a.window, encoding="utf-8").read()
    lines = [ln for ln in text.splitlines() if ln.strip()]
    llm = LLMClient()
    out = run_case("cli", lines, TriageAgent(llm),
                   ContextAgent(llm, MCPClient(), None if a.no_kb_integrity else load_manifest()))
    print(json.dumps({k: v for k, v in out.items() if k != "trace"}, indent=2))


if __name__ == "__main__":
    main()
