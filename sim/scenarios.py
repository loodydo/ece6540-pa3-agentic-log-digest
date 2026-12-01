"""Synthetic FDIR event windows with ground truth.

A window is what the onboard pipeline receives when an FDIR flag asserts: 330 s of
decommutated telemetry (1 Hz, 14 channels, engineering units per icd_v3), subsystem
event logs, and the trigger record. Ground truth (which records are diagnostic and
which procedure applies) is returned separately and never shown to the pipeline.

12 templates x 5 variants = 60 windows. Several templates share one FDIR symptom code,
so the evidence, not the code, decides the procedure. Two templates have no onboard
procedure: a held-out cause behind a known code, and a code missing from the corpus.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ICD = json.loads((Path(__file__).resolve().parent.parent / "data" / "icd_v3.json").read_text(encoding="utf-8"))
T_PRE, T_POST = 300, 30           # window: [trigger - 300 s, trigger + 30 s]
REL = np.arange(-T_PRE, T_POST + 1, dtype=float)
EPOCH = 812_000_000.0              # spacecraft time (s since mission epoch)

NOMINAL = {  # mean, noise sd (engineering units, icd_v3)
    "EPS_BATT_V": (29.6, 0.04), "EPS_BATT_I": (1.4, 0.08), "EPS_BATT_T": (18.0, 0.15),
    "EPS_CELL4_V": (3.70, 0.004), "EPS_SA1_I": (2.10, 0.03), "EPS_SA2_I": (2.08, 0.03),
    "EPS_SA3_I": (2.12, 0.03), "EPS_PL_I": (1.80, 0.04), "TCS_RAD1_T": (4.0, 0.3),
    "ADCS_ATT_ERR": (0.020, 0.004), "ADCS_RW3_SPD": (2100.0, 6.0), "ADCS_RW3_I": (0.34, 0.015),
    "COM_PA_T": (38.0, 0.3), "CDH_CPU_LOAD": (42.0, 2.5),
}


def _ramp(x, t0, t1, v1):
    """Linear ramp from the value at t0 to v1 at t1, then hold."""
    i0, i1 = int(t0 + T_PRE), int(t1 + T_PRE)
    v0 = x[i0]
    x[i0:i1 + 1] += np.linspace(0, v1 - v0, i1 - i0 + 1)
    x[i1 + 1:] += v1 - v0


def _step(x, t0, v):
    i0 = int(t0 + T_PRE)
    x[i0:] += v - x[i0]


# Each template: fault code, severity, subsystem, trigger text, procedure (None = no
# onboard procedure applies), and a function that perturbs telemetry and returns
# [(t_rel, src, lvl, msg, is_diagnostic)] plus diagnostic channels.
def eps_sa_open(tm, r):
    on = r.uniform(-240, -60)
    _step(tm["EPS_SA3_I"], on, 0.02)
    _ramp(tm["EPS_BATT_I"], on, 0, -1.2)
    _ramp(tm["EPS_BATT_V"], on, 0, r.uniform(24.5, 24.8))
    return [(on + 1, "EPS", "WARN", "SA string 3 current below threshold (0.02 A) while sunlit", True)], ["EPS_SA3_I", "EPS_BATT_V"]


def eps_cell_short(tm, r):
    on = r.uniform(-200, -60)
    _step(tm["EPS_CELL4_V"], on, 3.05)
    _ramp(tm["EPS_BATT_V"], on, 0, r.uniform(24.6, 24.9))
    _ramp(tm["EPS_BATT_T"], on, 0, 21.0)
    return [(on + 2, "EPS", "ERR", "BMS cell 4 voltage 3.05 V below balance band", True),
            (-30, "EPS", "WARN", "BMS cell imbalance 0.65 V", False)], ["EPS_CELL4_V", "EPS_BATT_V"]


def eps_load_overcurrent(tm, r):
    on = r.uniform(-90, -20)
    _step(tm["EPS_PL_I"], on, 5.6)
    _ramp(tm["EPS_BATT_I"], on, 0, -6.5)
    _ramp(tm["EPS_BATT_V"], on, 0, r.uniform(24.6, 24.9))
    return [(on - 1, "PAY", "INFO", "payload power-on sequence step 4", False),
            (on + 2, "EPS", "WARN", "payload load current 5.6 A above LCL7 warning level", True),
            (1.0, "EPS", "ERR", "LCL7 (PAYLOAD) overcurrent trip", False)], ["EPS_PL_I", "EPS_BATT_V"]


def eps_harness_short(tm, r):            # held-out cause: its procedure is not onboard
    on = r.uniform(-180, -60)
    _ramp(tm["EPS_BATT_I"], on, 0, 0.9)
    _ramp(tm["EPS_BATT_V"], on, 0, r.uniform(24.7, 24.9))
    return [(on + 5, "EPS", "ERR", "chassis isolation monitor: leakage 0.42 A to structure", True)], ["EPS_BATT_V"]


def tcs_heater_stuck(tm, r):
    on = r.uniform(-280, -120)
    _ramp(tm["EPS_BATT_T"], on, 0, r.uniform(40.6, 41.8))
    return [(on, "TCS", "INFO", "HTR2 command OPEN", False),
            (on + 1, "TCS", "WARN", "HTR2 relay state CLOSED, commanded OPEN", True)], ["EPS_BATT_T"]


def tcs_radiator_sun(tm, r):
    on = r.uniform(-280, -150)
    _ramp(tm["TCS_RAD1_T"], on, 0, r.uniform(44, 48))
    _ramp(tm["EPS_BATT_T"], on + 30, 0, r.uniform(40.5, 41.5))
    return [(on, "ADCS", "WARN", "mode change FINE_POINT -> SUN_SAFE (FDIR ADCS_F002)", True),
            (on + 60, "TCS", "WARN", "radiator RAD1 temperature rising 0.3 C/s", False)], ["TCS_RAD1_T", "EPS_BATT_T"]


def adcs_rw_friction(tm, r):
    on = r.uniform(-200, -40)
    _ramp(tm["ADCS_RW3_I"], on, 0, r.uniform(1.5, 1.8))
    _ramp(tm["ADCS_RW3_SPD"], on, 0, 1500)
    _ramp(tm["ADCS_ATT_ERR"], on, 0, r.uniform(0.7, 0.9))
    return [(on + 4, "ADCS", "WARN", "RW3 torque command saturated, speed error 600 rpm", True)], ["ADCS_RW3_I", "ADCS_ATT_ERR"]


def adcs_str_loss(tm, r):
    on = r.uniform(-150, -30)
    _ramp(tm["ADCS_ATT_ERR"], on, 0, r.uniform(0.6, 0.8))
    return [(on, "ADCS", "WARN", "STR1 no valid solution (sun exclusion 18.2 deg)", True),
            (on + 1, "ADCS", "INFO", "attitude source fallback to SUN_SENSOR", False)], ["ADCS_ATT_ERR"]


def cdh_edac(tm, r):
    _ramp(tm["CDH_CPU_LOAD"], -2, 0, 4.0)
    return [(-3, "CDH", "ERR", "EDAC uncorrectable error at 0x4002A1C0", True),
            (-1, "CDH", "WARN", "reset cause MEM_ERR, boot count 412", False)], []


def cdh_watchdog(tm, r):
    on = r.uniform(-120, -40)
    _ramp(tm["CDH_CPU_LOAD"], on, -2, 97.0)
    return [(on + 10, "CDH", "WARN", "task ADCS_CTRL overrun 3 cycles", True),
            (-1, "CDH", "WARN", "reset cause WDT, boot count 412", False)], ["CDH_CPU_LOAD"]


def com_pa_overtemp(tm, r):
    on = r.uniform(-290, -150)
    _ramp(tm["COM_PA_T"], on, 0, r.uniform(66, 68))
    return [(on, "COM", "INFO", "downlink session start, duty 100%", False),
            (-2, "COM", "WARN", "PA temperature 66.8 C exceeds 65 C limit", True)], ["COM_PA_T"]


def pay_fpga_crc(tm, r):                 # fault code absent from the onboard corpus
    return [(-5, "PAY", "ERR", "payload FPGA configuration CRC mismatch, frame 0x1F3", True),
            (-1, "PAY", "WARN", "payload processing halted", False)], []


TEMPLATES = [
    # name, fault_id, sev, subsystem, trigger text, procedure, perturb
    ("eps_sa_open", "EPS_F012", 3, "EPS", "Battery undervoltage", "PROC-EPS-012A", eps_sa_open),
    ("eps_cell_short", "EPS_F012", 3, "EPS", "Battery undervoltage", "PROC-EPS-012B", eps_cell_short),
    ("eps_load_overcurrent", "EPS_F012", 3, "EPS", "Battery undervoltage", "PROC-EPS-012C", eps_load_overcurrent),
    ("eps_harness_short", "EPS_F012", 3, "EPS", "Battery undervoltage", None, eps_harness_short),
    ("tcs_heater_stuck", "TCS_F004", 3, "TCS", "Battery overtemperature", "PROC-TCS-004A", tcs_heater_stuck),
    ("tcs_radiator_sun", "TCS_F004", 3, "TCS", "Battery overtemperature", "PROC-TCS-004B", tcs_radiator_sun),
    ("adcs_rw_friction", "ADCS_F021", 3, "ADCS", "Attitude error exceedance", "PROC-ADCS-021A", adcs_rw_friction),
    ("adcs_str_loss", "ADCS_F021", 3, "ADCS", "Attitude error exceedance", "PROC-ADCS-021B", adcs_str_loss),
    ("cdh_edac", "CDH_F010", 4, "CDH", "Unexpected processor reset", "PROC-CDH-010A", cdh_edac),
    ("cdh_watchdog", "CDH_F010", 4, "CDH", "Unexpected processor reset", "PROC-CDH-010B", cdh_watchdog),
    ("com_pa_overtemp", "COM_F003", 2, "COM", "Transmitter shutdown", "PROC-COM-003A", com_pa_overtemp),
    ("pay_fpga_crc", "PAY_F001", 2, "PAY", "Payload processor fault", None, pay_fpga_crc),
]

DISTRACTORS = [
    ("COM", "WARN", "beacon retry 1"),
    ("CDH", "WARN", "SD card write latency 48 ms"),
    ("PAY", "WARN", "detector temperature 21.9 C above setpoint"),
    ("EPS", "WARN", "MPPT step limit reached"),
    ("TCS", "WARN", "HTR1 duty cycle 78%"),
]


def make_window(i: int):
    """Window i (deterministic). Returns (window, truth)."""
    name, fault, sev, subsys, trig_msg, proc, perturb = TEMPLATES[i % len(TEMPLATES)]
    r = np.random.default_rng(1000 + i)
    t0 = EPOCH + 5400.0 * i + r.uniform(0, 600)

    tm = {ch: m + r.normal(0, sd, REL.size) for ch, (m, sd) in NOMINAL.items()}
    cause, gt_channels = perturb(tm, r)
    for ch, series in tm.items():          # sensors saturate at their physical range
        lo, hi = ICD["channels"][ch]["phys"]
        np.clip(series, lo, hi, out=series)

    logs = [(t, s, l, m, gt) for (t, s, l, m, gt) in cause]
    hk = int(r.choice([10, 20, 30]))
    seq = int(r.integers(1000, 9000))
    for t in np.arange(-T_PRE + r.uniform(0, hk), T_POST, hk):
        seq += 1
        logs.append((t, "CDH", "INFO", f"HK packet 0x0812 generated seq={seq}", False))
    for t in np.arange(-T_PRE + r.uniform(0, 30), T_POST, 30):
        k = int(t + T_PRE)
        logs.append((t, "EPS", "INFO", f"MPPT tracking SA1 {tm['EPS_SA1_I'][k]:.2f} A SA2 {tm['EPS_SA2_I'][k]:.2f} A "
                                       f"SA3 {tm['EPS_SA3_I'][k]:.2f} A", False))
        logs.append((t + 3, "ADCS", "INFO", "mode FINE_POINT, est STR1, rate 0.002 deg/s", False))
    for t in np.arange(-T_PRE + r.uniform(0, 60), T_POST, 60):
        logs.append((t, "COM", "INFO", f"downlink queue depth {int(r.integers(0, 9))}", False))
        logs.append((t + 7, "TCS", "INFO", f"HTR1 duty {int(r.integers(20, 45))}%", False))
    for s, l, m in r.permutation(np.array(DISTRACTORS, dtype=object))[: int(r.integers(1, 4))]:
        logs.append((r.uniform(-280, -5), s, l, m, False))
    if r.random() < 0.6:                       # transient flag repeated verbatim (dedup case)
        ts = r.uniform(-280, -60)
        logs += [(ts + 2 * j, "ADCS", "WARN", "magnetometer saturation flag (transient)", False)
                 for j in range(int(r.integers(4, 11)))]
    if r.random() < 0.4:                       # log storm with counters (cannot be deduplicated)
        ts, n = r.uniform(-290, -120), int(r.integers(30, 61))
        logs += [(ts + 1.5 * j, "COM", "INFO", f"frame CRC retry seq={j}", False) for j in range(n)]
    logs.append((2.0, "FDIR", "INFO", f"{fault} response executed, safing level 1", False))

    logs.sort(key=lambda x: x[0])
    log_recs = [{"t": round(t0 + t, 3), "src": s, "lvl": l, "msg": m} for t, s, l, m, _ in logs]
    gt_rids = [k for k, (*_, gt) in enumerate(logs) if gt]
    telemetry = [{"t": round(t0 + rt, 3), "ch": ch, "v": round(float(v), 4)}
                 for ch, series in tm.items() for rt, v in zip(REL, series)]

    window = {
        "contract": "window_v1", "window_id": f"W{i:03d}", "icd_version": "icd_v3",
        "trigger": {"t": round(t0, 3), "fault_id": fault, "severity": sev, "subsystem": subsys, "msg": trig_msg},
        "telemetry": telemetry, "logs": log_recs,
    }
    truth = {"window_id": window["window_id"], "template": name, "procedure": proc or "NONE",
             "gt_log_rids": gt_rids, "gt_channels": gt_channels}
    return window, truth


def make_suite(n: int = 60):
    return [make_window(i) for i in range(n)]
