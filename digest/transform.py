"""Transformation stage: validated window -> numbered, token-budgeted context (C2).

1. One FDIR line for the trigger; log lines with repeats collapsed (same text within 60 s).
2. Telemetry never reaches the model raw: each channel becomes at most one line, emitted
   only if it violated an operational limit (VIOL) or changed by more than its ICD delta (CHG).
3. Lines are numbered L001.. in time order *before* clipping, so ids are stable and gaps
   show what was dropped.
4. Clipping to the token budget keeps the highest-priority lines nearest the trigger
   (trigger, then ERR/VIOL/DQ, WARN, CHG, INFO). FI-1 swaps this for head truncation.
"""
from __future__ import annotations

import numpy as np

from .contracts import LEVEL_PRIORITY, Context, Line, check_context

DEDUP_GAP_S = 60.0


def fmt(v: float) -> str:
    a = abs(v)
    return f"{v:.0f}" if a >= 100 else f"{v:.1f}" if a >= 10 else f"{v:.2f}"


def channel_line(ch: str, t: np.ndarray, v: np.ndarray, spec: dict):
    if v.size == 0:
        return None
    first, last, unit = v[0], v[-1], spec["unit"]
    if spec["op"] is not None:
        lo, hi = spec["op"]
        viol = (v < lo) | (v > hi)
        if viol.any():
            k = int(np.argmax(viol))
            ext = v.min() if (v < lo).sum() >= (v > hi).sum() else v.max()
            word = "min" if ext < lo else "max"
            return (float(t[k]), "TLM", "VIOL",
                    f"{ch} {fmt(first)}->{fmt(last)} {unit} {word} {fmt(ext)} lim {fmt(lo)}..{fmt(hi)} "
                    f"viol {int(viol.sum())}s", ("tlm", ch))
    dev = v - first
    over = np.abs(dev) >= spec["delta"]
    if over.any():
        k = int(np.argmax(over))
        return (float(t[k]), "TLM", "CHG", f"{ch} {fmt(first)}->{fmt(last)} {unit} change {fmt(last - first)}",
                ("tlm", ch))
    return None


def build_lines(vw, icd) -> list:
    trig = vw.trigger
    drafts = [(0.0, "FDIR", "TRIGGER", f"SEV{trig['severity']} {trig['fault_id']} {trig['msg']}", ("trigger",))]

    open_keys, merged = {}, []          # collapse repeats of the same message
    for rid, t, src, lvl, msg in sorted(vw.logs, key=lambda x: x[1]):
        key = (src, lvl, msg)
        if key in open_keys and t - merged[open_keys[key]]["last"] <= DEDUP_GAP_S:
            m = merged[open_keys[key]]
            m["n"] += 1
            m["last"] = t
            m["rids"].append(rid)
        else:
            open_keys[key] = len(merged)
            merged.append({"t": t, "last": t, "src": src, "lvl": lvl, "msg": msg, "n": 1, "rids": [rid]})
    for m in merged:
        suffix = f" [x{m['n']} over {m['last'] - m['t']:.0f}s]" if m["n"] > 1 else ""
        drafts.append((m["t"], m["src"], m["lvl"], m["msg"] + suffix, ("log", *m["rids"])))

    for ch, (t, v) in vw.series.items():
        d = channel_line(ch, t, v, icd["channels"][ch])
        if d:
            drafts.append(d)
    for ch, n_bad, n, lo, hi, unit in vw.dq:
        drafts.append((0.0, "DQ", "DQ", f"{ch} quarantined: {n_bad}/{n} samples outside physical range "
                                        f"{lo}..{hi} {unit}", ("dq", ch)))
    for ch in vw.stats.get("missing_channels", []):
        drafts.append((0.0, "DQ", "DQ", f"{ch} no samples in window", ("dq", ch)))

    drafts.sort(key=lambda d: (d[0], LEVEL_PRIORITY[d[2]]))
    return [Line(f"L{i + 1:03d}", round(t, 1), src, lvl, msg, prov)
            for i, (t, src, lvl, msg, prov) in enumerate(drafts)]


def clip(lines: list, budget: int, count, mode: str) -> list:
    cost = {ln.id: count(ln.render() + "\n") for ln in lines}
    total, kept = 0, []
    if mode == "head":                  # FI-1 injection: keep the oldest lines until full
        for ln in lines:
            if total + cost[ln.id] > budget:
                break
            kept.append(ln)
            total += cost[ln.id]
    else:                               # designed: priority first, nearest the trigger first
        for ln in sorted(lines, key=lambda ln: (ln.prio, abs(ln.t))):
            if total + cost[ln.id] <= budget:
                kept.append(ln)
                total += cost[ln.id]
    return sorted(kept, key=lambda ln: ln.id)


def transform(vw, icd, cfg, count) -> Context:
    lines = build_lines(vw, icd)
    budget = cfg.n_ctx - cfg.reserve - cfg.overhead
    kept = clip(lines, budget, count, cfg.clip_mode)
    ctx = Context(
        window_id=vw.window_id, trigger=vw.trigger, lines=kept, all_lines=lines,
        trigger_id=next(ln.id for ln in lines if ln.lvl == "TRIGGER"),
        n_dropped=len(lines) - len(kept),
        ctx_tokens=count("\n".join(ln.render() for ln in kept)), budget=budget,
        quarantined=[d[0] for d in vw.dq])
    check_context(ctx, hardened=cfg.c2_invariants)
    return ctx
