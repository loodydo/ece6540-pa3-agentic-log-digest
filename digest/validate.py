"""Validation stage: enforce contract C1 (window_v1) on the raw FDIR window.

Fatal problems (wrong contract or ICD version, missing/malformed trigger, oversize window)
raise ContractViolation. Record-level problems drop the record and are counted, never
imputed. With physical-range checking on [hardened, FI-2], a channel whose samples fall
outside the sensor's physical range is quarantined and reported as a DQ line, because a
unit change upstream (K reported as C) passes every type check.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from .contracts import PRINTABLE, WINDOW_V, require

FAULT_ID = re.compile(r"^[A-Z]{2,4}_F\d{3}$")
SUBSYSTEMS = {"EPS", "TCS", "ADCS", "CDH", "COM", "PAY", "PRP", "FDIR"}
LEVELS = {"INFO", "WARN", "ERR"}
MAX_TLM, MAX_LOGS = 20_000, 5_000
T_PRE, T_POST = 300.0, 30.0
QUARANTINE_FRACTION = 0.05


@dataclass
class ValidWindow:
    window_id: str
    trigger: dict
    series: dict                      # channel -> (t_rel array, value array), time-sorted
    logs: list                        # (rid, t_rel, src, lvl, msg), rid = index in the input
    dq: list = field(default_factory=list)       # (channel, n_bad, n, lo, hi, unit)
    stats: dict = field(default_factory=dict)


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate(window: dict, icd: dict, physical_ranges: bool) -> ValidWindow:
    require(isinstance(window, dict), "C1_TYPE", "window must be an object")
    require(window.get("contract") == WINDOW_V, "C1_VERSION", str(window.get("contract")))
    require(window.get("icd_version") == icd["version"], "C1_ICD", str(window.get("icd_version")))
    trig = window.get("trigger")
    require(isinstance(trig, dict), "C1_TRIGGER", "missing trigger")
    require(_num(trig.get("t")), "C1_TRIGGER", "trigger.t")
    require(isinstance(trig.get("fault_id"), str) and FAULT_ID.match(trig["fault_id"]), "C1_TRIGGER", "fault_id")
    require(trig.get("severity") in (1, 2, 3, 4), "C1_TRIGGER", "severity 1..4")
    require(trig.get("subsystem") in SUBSYSTEMS, "C1_TRIGGER", "subsystem")
    require(isinstance(trig.get("msg"), str) and PRINTABLE.match(trig["msg"]) and len(trig["msg"]) <= 80,
            "C1_TRIGGER", "msg")
    tel, logs = window.get("telemetry"), window.get("logs")
    require(isinstance(tel, list) and isinstance(logs, list), "C1_TYPE", "telemetry/logs must be lists")
    require(len(tel) <= MAX_TLM and len(logs) <= MAX_LOGS, "C1_SIZE", f"{len(tel)} samples, {len(logs)} logs")

    t0 = float(trig["t"])
    dropped_tlm, dropped_log = Counter(), Counter()
    raw = defaultdict(list)
    for rec in tel:
        if not (isinstance(rec, dict) and _num(rec.get("t")) and isinstance(rec.get("ch"), str)):
            dropped_tlm["malformed"] += 1
        elif rec["ch"] not in icd["channels"]:
            dropped_tlm["unknown_channel"] += 1
        elif not _num(rec.get("v")):
            dropped_tlm["non_finite"] += 1          # missing-data policy: drop, never impute
        elif not (-T_PRE <= rec["t"] - t0 <= T_POST):
            dropped_tlm["outside_window"] += 1
        else:
            raw[rec["ch"]].append((rec["t"] - t0, float(rec["v"])))

    series, dq = {}, []
    for ch, samples in raw.items():
        samples.sort()
        t = np.array([s[0] for s in samples])
        v = np.array([s[1] for s in samples])
        if physical_ranges:
            spec = icd["channels"][ch]
            lo, hi = spec["phys"]
            bad = (v < lo) | (v > hi)
            if bad.mean() > QUARANTINE_FRACTION:       # systematic: unit or calibration error
                dq.append((ch, int(bad.sum()), int(v.size), lo, hi, spec["unit"]))
                continue
            t, v = t[~bad], v[~bad]                     # isolated glitches: drop the samples
            dropped_tlm["out_of_physical_range"] += int(bad.sum())
        series[ch] = (t, v)

    valid_logs = []
    for rid, rec in enumerate(logs):
        if not (isinstance(rec, dict) and _num(rec.get("t")) and rec.get("src") in SUBSYSTEMS
                and rec.get("lvl") in LEVELS and isinstance(rec.get("msg"), str)):
            dropped_log["malformed"] += 1
            continue
        if not (-T_PRE <= rec["t"] - t0 <= T_POST):
            dropped_log["outside_window"] += 1
            continue
        msg = rec["msg"][:160]
        if not PRINTABLE.match(msg):
            msg = "".join(c if " " <= c <= "~" else "?" for c in msg)
            dropped_log["sanitized"] += 1
        valid_logs.append((rid, rec["t"] - t0, rec["src"], rec["lvl"], msg))

    missing = [ch for ch, s in icd["channels"].items() if s["subsys"] == trig["subsystem"] and ch not in raw]
    stats = {"tlm_in": len(tel), "log_in": len(logs), "tlm_dropped": dict(dropped_tlm),
             "log_dropped": dict(dropped_log), "channels": len(series), "quarantined": [d[0] for d in dq],
             "missing_channels": missing}
    trigger = {**trig, "t": t0}
    return ValidWindow(window.get("window_id", "?"), trigger, series, valid_logs, dq, stats)
