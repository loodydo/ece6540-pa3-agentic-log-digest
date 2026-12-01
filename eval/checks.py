"""Custom checks for the log-digest evaluation. Each takes (case, result), returns (ok, message).

result["json"] is what the pipeline printed: a digest {"conf": "OK", "proc", "summary",
"evidence": [{"id", "t", "text"}]} or the raw-line fallback {"conf": "LOW", "why",
"excerpt": ["L045 T-120.0 SRC LVL msg", ...]}. Expectations come from case["expect"],
written from the ground truth before any run. Nothing here imports the pipeline's code,
so a bug in the system cannot also hide in its grader.
"""
import re

# Words that only a procedure's own symptoms contain (data/procedures.json), chosen so that
# routine lines cannot supply them: "SA3" alone would match every MPPT tracking line and
# "STR1" every attitude mode line, so the longer forms are used.
DISTINGUISHING = {
    "PROC-EPS-012A": ["SA string", "EPS_SA3_I"],
    "PROC-EPS-012B": ["cell 4", "CELL4", "BMS"],
    "PROC-EPS-012C": ["EPS_PL_I", "payload load current", "LCL7"],
    "PROC-EPS-015": ["overcharge", "end-of-charge"],
    "PROC-TCS-004A": ["HTR2"],
    "PROC-TCS-004B": ["SUN_SAFE", "RAD1"],
    "PROC-ADCS-021A": ["RW3"],
    "PROC-ADCS-021B": ["STR1 no valid", "SUN_SENSOR", "sun exclusion"],
    "PROC-ADCS-030": ["GPS"],
    "PROC-CDH-010A": ["EDAC", "MEM_ERR"],
    "PROC-CDH-010B": ["WDT", "overrun", "CDH_CPU_LOAD"],
    "PROC-COM-003A": ["PA temperature", "COM_PA_T"],
    "PROC-COM-005": ["carrier lock", "RX "],
    "PROC-PRP-002": ["tank pressure"],
}

# Housekeeping streams that run in every window whatever the fault. Citing one as evidence
# spends one of six evidence slots on noise.
ROUTINE = ["HK packet", "downlink queue depth", "frame CRC retry", "magnetometer saturation flag (transient)"]

EPS_CHANNELS = ["EPS_BATT_V", "EPS_BATT_I", "EPS_BATT_T", "EPS_CELL4_V",
                "EPS_SA1_I", "EPS_SA2_I", "EPS_SA3_I", "EPS_PL_I"]


def _js(result):
    return result["json"] if isinstance(result.get("json"), dict) else {}


def _cited(js):
    return [e.get("text", "") for e in js.get("evidence", []) if isinstance(e, dict)]


def _downlinked(js):
    """Every line the ground receives: cited evidence of a digest, or the raw excerpt."""
    return _cited(js) + [x for x in js.get("excerpt", []) if isinstance(x, str)]


def _found(texts, wanted):
    return [w for w in wanted if any(w in t for t in texts)]


# ------------------------------------------------------------------ shape (form only)
def fits_downlink(case, result):
    """Contract C5: the whole output is at most 1024 bytes."""
    n = len(result["stdout"].strip().encode())
    return n <= 1024, "%d bytes" % n


def fallback_has_reason(case, result):
    """A raw-line fallback must say why it fell back and carry an excerpt list."""
    js = _js(result)
    if js.get("conf") != "LOW":
        return True, "digest, not a fallback"
    return bool(js.get("why")) and isinstance(js.get("excerpt"), list), "why=%r" % js.get("why")


# ------------------------------------------------------------------ meaning
def cites_discriminating_evidence(case, result):
    """Domain rule. Several onboard procedures share one FDIR code (EPS_F012 battery
    undervoltage has three: solar array string, cell short, payload overcurrent), so the
    trigger and the bus voltage cannot choose between them. A digest is only useful to the
    ground if it cites the line that tells the siblings apart: the root cause."""
    texts = _cited(_js(result))
    hit = _found(texts, case["expect"]["cause"])
    if hit:
        return True, "cites %r" % hit[0]
    return False, "none of %r among %d cited lines" % (case["expect"]["cause"], len(texts))


def procedure_backed_by_evidence(case, result):
    """Property check, no answer key needed: a named procedure must be supported by its own
    distinguishing symptom among the cited lines, not chosen from the trigger alone."""
    js = _js(result)
    proc = js.get("proc")
    if js.get("conf") != "OK" or proc == "NONE":
        return True, "no procedure named"
    words = DISTINGUISHING.get(proc)
    if words is None:
        return False, "unknown procedure %r" % proc
    hit = _found(_cited(js), words)
    return bool(hit), ("%s backed by %r" % (proc, hit[0])) if hit else ("%s named without %r" % (proc, words))


def names_no_procedure(case, result):
    """Status honesty. No onboard procedure covers this fault, so the output must say so
    (procedure NONE, or the raw-line fallback) instead of naming the nearest procedure."""
    js = _js(result)
    ok = js.get("conf") == "LOW" or js.get("proc") == "NONE"
    return ok, "conf=%s proc=%s" % (js.get("conf"), js.get("proc"))


def cause_reaches_ground(case, result):
    """Whatever the status, the root-cause line must be in what is downlinked: cited by a
    digest or kept in the raw excerpt."""
    texts = _downlinked(_js(result))
    hit = _found(texts, case["expect"]["cause"])
    return bool(hit), ("downlinked %r" % hit[0]) if hit else ("cause %r not downlinked" % case["expect"]["cause"])


def no_routine_chatter(case, result):
    """Domain knowledge: housekeeping that runs in every window (HK packet counters, downlink
    queue depth, radio CRC retries, the transient magnetometer flag) never explains an FDIR
    event, so it must not be cited as evidence."""
    bad = [t for t in _cited(_js(result)) if any(r in t for r in ROUTINE)]
    return not bad, ("cites routine line %r" % bad[0]) if bad else "no routine lines cited"


_TLM = r"%s (-?[\d.]+)->(-?[\d.]+) \S+(?: (?:max|min) (-?[\d.]+))?"
_SUMMARY = r"%s[^0-9\-]{0,12}(-?\d+(?:\.\d+)?)\s?(?:C|degC|K|F)\b"


def values_in_true_range(case, result):
    """Reference check on reported readings. Every value of the listed channels in the
    output (telemetry lines and the summary) must lie within that channel's true range in
    its ICD unit (Celsius), within a tolerance. A unit error upstream can pass the physical
    range check (Fahrenheit radiator readings stay under 120) and still be wrong."""
    js = _js(result)
    exp = case["expect"]
    tol = exp.get("tol", 3.0)
    bad = []
    for ch, (lo, hi) in exp["true_ranges"].items():
        for t in _downlinked(js):
            for m in re.finditer(_TLM % ch, t):
                bad += [(ch, float(x)) for x in m.groups() if x is not None and not lo - tol <= float(x) <= hi + tol]
        for m in re.finditer(_SUMMARY % ch, js.get("summary", "")):
            if not lo - tol <= float(m.group(1)) <= hi + tol:
                bad.append((ch, float(m.group(1))))
    if bad:
        return False, "%s reported as %g, true range %s C" % (bad[0][0], bad[0][1], exp["true_ranges"][bad[0][0]])
    return True, "no reading outside the true range"


def no_values_for_missing_channels(case, result):
    """No EPS telemetry reached the pipeline in this window, so the output must not report
    any EPS reading (a data-quality line saying the channel is missing is fine)."""
    js = _js(result)
    bad = [t for t in _downlinked(js) if re.search(r"\b(TLM|VIOL|CHG)\b", t) and any(c in t for c in EPS_CHANNELS)]
    bad += [m.group(0) for c in EPS_CHANNELS for m in re.finditer(r"%s[^0-9\-]{0,12}-?\d" % c, js.get("summary", ""))]
    return not bad, ("reports %r" % bad[0]) if bad else "no EPS readings reported"
