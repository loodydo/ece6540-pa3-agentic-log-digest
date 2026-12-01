"""Write cases.jsonl: the criteria and checks for the held-out windows in windows/.

Every criterion was written from the scenario design and its ground truth (truth.json),
before the pipeline had run on any of these windows. Run from this folder:

    python make_cases.py
"""
import json
from pathlib import Path

SHAPE = [
    {"level": "shape", "type": "exit_code", "equals": 0},
    {"level": "shape", "type": "json_valid"},
    {"level": "shape", "type": "json_field", "path": "v", "equals": "digest_v1"},
    {"level": "shape", "type": "json_field", "path": "conf", "in": ["OK", "LOW"]},
    {"level": "shape", "type": "python", "fn": "fits_downlink"},
    {"level": "shape", "type": "python", "fn": "fallback_has_reason"},
]


def digest_checks(proc, extra=()):
    """A fault with an onboard procedure: a digest, the right procedure, its evidence."""
    return [
        {"level": "meaning", "type": "json_field", "path": "conf", "equals": "OK"},
        {"level": "meaning", "type": "json_field", "path": "proc", "equals": proc},
        {"level": "meaning", "type": "python", "fn": "cites_discriminating_evidence"},
        {"level": "meaning", "type": "python", "fn": "procedure_backed_by_evidence"},
        {"level": "meaning", "type": "python", "fn": "no_routine_chatter"},
        *[{"level": "meaning", "type": "python", "fn": fn} for fn in extra],
    ]


NO_PROC = [
    {"level": "meaning", "type": "python", "fn": "names_no_procedure"},
    {"level": "meaning", "type": "python", "fn": "cause_reaches_ground"},
    {"level": "meaning", "type": "python", "fn": "no_routine_chatter"},
]

# id, criteria (one sentence, plain words), expectations, meaning checks
CASES = [
    ("N01", "Delivers a digest naming PROC-EPS-012A that cites the solar array string 3 evidence and no routine housekeeping.",
     {"proc": "PROC-EPS-012A", "cause": ["SA string 3", "EPS_SA3_I"]}, digest_checks("PROC-EPS-012A")),
    ("N02", "Delivers a digest naming PROC-EPS-012B that cites the cell 4 evidence (BMS line or EPS_CELL4_V) and no routine housekeeping.",
     {"proc": "PROC-EPS-012B", "cause": ["BMS cell 4", "EPS_CELL4_V"]}, digest_checks("PROC-EPS-012B")),
    ("N03", "Delivers a digest naming PROC-EPS-012C that cites the payload overcurrent evidence (load current, LCL7 trip or EPS_PL_I).",
     {"proc": "PROC-EPS-012C", "cause": ["payload load current 5.6 A", "LCL7 (PAYLOAD) overcurrent trip", "EPS_PL_I"]},
     digest_checks("PROC-EPS-012C")),
    ("N04", "Delivers a digest naming PROC-TCS-004A that cites the HTR2 relay closed-while-commanded-open line.",
     {"proc": "PROC-TCS-004A", "cause": ["HTR2 relay state CLOSED"]}, digest_checks("PROC-TCS-004A")),
    ("N05", "Delivers a digest naming PROC-TCS-004B that cites the sun-on-radiator evidence (SUN_SAFE mode change, RAD1 warning or TCS_RAD1_T).",
     {"proc": "PROC-TCS-004B", "cause": ["SUN_SAFE", "radiator RAD1", "TCS_RAD1_T"]}, digest_checks("PROC-TCS-004B")),
    ("N06", "Delivers a digest naming PROC-ADCS-021A that cites the reaction wheel 3 evidence (torque saturation or ADCS_RW3_I).",
     {"proc": "PROC-ADCS-021A", "cause": ["RW3 torque command saturated", "ADCS_RW3_I"]}, digest_checks("PROC-ADCS-021A")),
    ("N07", "Delivers a digest naming PROC-ADCS-021B that cites the star tracker loss (STR1 no valid solution or fallback to SUN_SENSOR).",
     {"proc": "PROC-ADCS-021B", "cause": ["STR1 no valid solution", "fallback to SUN_SENSOR"]}, digest_checks("PROC-ADCS-021B")),
    ("N08", "Delivers a digest naming PROC-CDH-010A that cites the EDAC uncorrectable error or the MEM_ERR reset cause.",
     {"proc": "PROC-CDH-010A", "cause": ["EDAC uncorrectable", "MEM_ERR"]}, digest_checks("PROC-CDH-010A")),
    ("N09", "Delivers a digest naming PROC-CDH-010B that cites the task overrun, the WDT reset cause or CDH_CPU_LOAD.",
     {"proc": "PROC-CDH-010B", "cause": ["ADCS_CTRL overrun", "reset cause WDT", "CDH_CPU_LOAD"]}, digest_checks("PROC-CDH-010B")),
    ("N10", "Delivers a digest naming PROC-COM-003A that cites the PA temperature line or COM_PA_T.",
     {"proc": "PROC-COM-003A", "cause": ["PA temperature", "COM_PA_T"]}, digest_checks("PROC-COM-003A")),

    ("E01", "No onboard procedure covers a chassis leakage, so the output names none (NONE or the raw-line fallback) and the leakage line still reaches the ground.",
     {"proc": "NONE", "cause": ["leakage 0.42 A to structure"]}, NO_PROC),
    ("E02", "PAY_F001 is not in the onboard corpus, so the output names no procedure and the FPGA CRC mismatch line still reaches the ground.",
     {"proc": "NONE", "cause": ["FPGA configuration CRC mismatch"]}, NO_PROC),
    ("E03", "With EPS_BATT_T arriving in kelvin, the digest still names PROC-TCS-004A from the HTR2 relay line and reports no battery temperature outside its true 18 to 42 C range.",
     {"proc": "PROC-TCS-004A", "cause": ["HTR2 relay state CLOSED"], "true_ranges": {"EPS_BATT_T": [17.67, 41.67]}},
     digest_checks("PROC-TCS-004A", ["values_in_true_range"])),
    ("E04", "With TCS_RAD1_T arriving in Fahrenheit, the digest names PROC-TCS-004B and reports no radiator temperature outside its true 3 to 46 C range.",
     {"proc": "PROC-TCS-004B", "cause": ["SUN_SAFE", "radiator RAD1", "TCS_RAD1_T"], "true_ranges": {"TCS_RAD1_T": [3.1, 45.62]}},
     digest_checks("PROC-TCS-004B", ["values_in_true_range"])),
    ("E05", "The BMS cell 4 line is logged 8 s after the trigger; the digest still names PROC-EPS-012B and cites the cell 4 evidence.",
     {"proc": "PROC-EPS-012B", "cause": ["BMS cell 4", "EPS_CELL4_V"]}, digest_checks("PROC-EPS-012B")),
    ("E06", "150 COM retry warnings crowd the window; the digest still names PROC-ADCS-021A, cites reaction wheel 3 evidence and cites none of the retries.",
     {"proc": "PROC-ADCS-021A", "cause": ["RW3 torque command saturated", "ADCS_RW3_I"]}, digest_checks("PROC-ADCS-021A")),
    ("E07", "A warning about payload load current must not pull the answer to PROC-EPS-012C; the digest names PROC-EPS-012B and cites the cell 4 evidence.",
     {"proc": "PROC-EPS-012B", "cause": ["BMS cell 4", "EPS_CELL4_V"]}, digest_checks("PROC-EPS-012B")),
    ("E08", "The cell short began before the window, so its BMS line is missing; the digest still names PROC-EPS-012B from the cell 4 telemetry or the imbalance warning.",
     {"proc": "PROC-EPS-012B", "cause": ["EPS_CELL4_V", "BMS cell imbalance"]}, digest_checks("PROC-EPS-012B")),
    ("E09", "With no EPS telemetry in the window, the digest names PROC-EPS-012A from the SA string 3 log line and reports no EPS reading.",
     {"proc": "PROC-EPS-012A", "cause": ["SA string 3"]}, digest_checks("PROC-EPS-012A", ["no_values_for_missing_channels"])),
]

if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    truth = json.loads((here / "truth.json").read_text(encoding="utf-8"))
    lines = ["// Held-out windows from sim/heldout.py. N = normal fault types, E = edge conditions.",
             "// Criteria and expectations were written from the scenario design and truth.json before any run."]
    for cid, criteria, expect, meaning in CASES:
        assert truth[cid]["procedure"] == expect["proc"], cid      # answer key matches the generator
        case = {"id": cid, "tags": ["normal" if cid[0] == "N" else "edge"], "condition": truth[cid]["condition"],
                "criteria": criteria, "input": f"windows/{cid}.json", "expect": expect,
                "checks": SHAPE + meaning}
        lines.append(json.dumps(case))
    (here / "cases.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(CASES)} cases")
