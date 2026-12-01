"""Constraints/policy stage: hard gates on the draft digest, then output (C5).

Part 1 gates: schema (C4), evidence resolves to input, retrieval floor, byte cap.
Hardened gates [FI-1, FI-4]: the trigger line must be cited (coverage), and every
identifier and number in the summary must appear in the cited lines, with the trigger's
subsystem or fault id named (grounding). Any failure routes to the raw excerpt, which is
built from the full transformed window, not the clipped context.
"""
from __future__ import annotations

import json
import re

from .contracts import DIGEST_V, check_digest

IDENT = re.compile(r"\b[A-Z][A-Z0-9]*_[A-Z0-9_]+\b|\b0x[0-9A-Fa-f]+\b|\b[A-Z]{2,}[0-9]+\b")
# A number is not glued to a name (no letter, digit or underscore before it) and is not the
# fraction of another number (no single "." before it). The second number of a range written
# "a..b", as in "lim 0.00..40.0", is a number of its own.
NUMBER = re.compile(r"(?<![A-Za-z0-9_])(?:(?<=\.\.)|(?<!\.))-?\d+(?:\.\d+)?")


def _size(d: dict) -> int:
    return len(json.dumps(d, separators=(",", ":")).encode())


def grounded(summary: str, cited_text: str, trigger: dict) -> bool:
    if any(i not in cited_text for i in IDENT.findall(summary)):
        return False
    have = {float(x) for x in NUMBER.findall(cited_text)}
    if any(float(x) not in have for x in NUMBER.findall(summary)):
        return False
    return trigger["fault_id"] in summary or re.search(rf"\b{trigger['subsystem']}\b", summary) is not None


def gates(draft: dict, prompt, ctx, cfg) -> dict:
    g = {"retrieval": prompt.retrieval_top >= cfg.bm25_floor,
         "bytes": _size(draft) <= cfg.max_digest_bytes}
    if cfg.grounding_gate:
        cited = {e["id"] for e in draft["evidence"]}
        text = " ".join(e["text"] for e in draft["evidence"])
        g["coverage"] = ctx.trigger_id in cited
        g["grounding"] = grounded(draft["summary"], text, ctx.trigger)
    return g


def raw_excerpt(ctx, reasons: list, max_bytes: int, trigger: dict | None = None) -> dict:
    """Low-confidence output: the highest-priority lines nearest the trigger, verbatim."""
    trig = ctx.trigger if ctx else trigger
    d = {"v": DIGEST_V, "win": ctx.window_id if ctx else "?", "fault": trig.get("fault_id", "?"),
         "sev": trig.get("severity", 0), "conf": "LOW", "why": reasons, "excerpt": []}
    if ctx:
        chosen = []
        for ln in sorted(ctx.all_lines, key=lambda ln: (ln.prio, abs(ln.t))):
            trial = sorted(chosen + [ln], key=lambda x: x.id)
            if _size({**d, "excerpt": [x.render() for x in trial]}) > max_bytes:
                continue
            chosen = trial
        d["excerpt"] = [x.render() for x in chosen]
    check_digest(d, max_bytes)
    return d


def finalize(draft: dict, g: dict, prompt, ctx, cfg) -> dict:
    failed = [k.upper() for k, ok in g.items() if not ok]
    if failed:
        return raw_excerpt(ctx, failed, cfg.max_digest_bytes)
    check_digest(draft, cfg.max_digest_bytes)               # C5
    return draft
