"""Postprocessing stage: raw model text (C4) -> draft digest.

The model cites line ids; the evidence text is copied from the context by code, so every
cited value is exact by construction (no model-generated mnemonics or hex codes).
"""
from __future__ import annotations

from .contracts import DIGEST_V, ContractViolation, parse_raw


def postprocess(raw, prompt, ctx) -> dict:
    obj = parse_raw(raw, prompt.schema)                     # C4 check
    by_id = {ln.id: ln for ln in ctx.lines}
    missing = [i for i in obj["evidence"] if i not in by_id]
    if missing:                                              # evidence must resolve to input
        raise ContractViolation("C4_EVIDENCE", f"unresolved {missing}")
    lines = [by_id[i] for i in sorted(set(obj["evidence"]))]
    trig = ctx.trigger
    return {
        "v": DIGEST_V, "win": ctx.window_id, "fault": trig["fault_id"], "sev": trig["severity"],
        "conf": "OK", "proc": obj["procedure"], "summary": obj["summary"],
        "evidence": [{"id": ln.id, "t": ln.t, "text": f"{ln.src} {ln.lvl} {ln.msg}"} for ln in lines],
    }
