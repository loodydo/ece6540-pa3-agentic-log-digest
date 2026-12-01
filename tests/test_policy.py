"""The grounding gate (digest/policy.py): what its number rule reads, the case that showed it
could not read the upper limit of a range, and the naming rule the Procedure agent is told."""
import pytest

from digest.agents import PROCEDURE_SYSTEM
from digest.policy import NUMBER, grounded

# Development window 4 as the 27B answered it at seed 1 on 2026-12-01
# (results/agents/27b_capped_smoke_gate_v1): the two cited lines in the form the gate reads them
# (L095 and L096), and the Procedure agent's summary, which quotes the upper limit of
# "lim 0.00..40.0". The gate refused it: it did not read the number that follows "..".
W4_TRIGGER = {"fault_id": "TCS_F004", "severity": 3, "subsystem": "TCS", "msg": "Battery overtemperature"}
W4_CITED = ("TLM VIOL EPS_BATT_T 18.2->41.4 C max 41.9 lim 0.00..40.0 viol 45s "
            "FDIR TRIGGER SEV3 TCS_F004 Battery overtemperature")
W4_SUMMARY = ("EPS_BATT_T rose 18.2->41.4 C (lim 40.0) triggering SEV3 TCS_F004 Battery overtemperature; "
              "no distinguishing evidence for sun/radiator or heater-relay cause in C")


def test_summary_quoting_the_upper_limit_of_a_range_is_grounded():
    assert len(W4_SUMMARY) == 160
    assert grounded(W4_SUMMARY, W4_CITED, W4_TRIGGER)


@pytest.mark.parametrize("text, numbers", [
    ("lim 0.00..40.0 viol 45s", ["0.00", "40.0", "45"]),      # both ends of a range (transform's VIOL line)
    ("physical range -40..125 C", ["-40", "125"]),            # the data-quality line, negative lower end
    ("lim -5.0..-1.5", ["-5.0", "-1.5"]),                     # negative upper end
    ("18.2->41.4 C max 41.9", ["18.2", "41.4", "41.9"]),      # first->last
    ("3/60 samples", ["3", "60"]),
    ("duty cycle 78%", ["78"]),
])
def test_number_rule_reads_every_number_of_the_line_formats(text, numbers):
    assert NUMBER.findall(text) == numbers


@pytest.mark.parametrize("text, numbers", [
    ("HTR2 SEV3 EPS_F012 L095", []),         # digits that belong to a name are not numbers
    ("HK packet 0x0812", ["0"]),             # a hex value is checked as a name, as before
    ("version 1.2.3", ["1.2"]),              # a fraction is not a number of its own
    ("[x6 over 120s]", ["120"]),             # the repeat count is not read, as before
])
def test_number_rule_still_skips_what_it_skipped(text, numbers):
    assert NUMBER.findall(text) == numbers


def test_a_limit_that_is_not_in_the_cited_lines_is_refused():
    assert not grounded(W4_SUMMARY.replace("lim 40.0", "lim 39.0"), W4_CITED, W4_TRIGGER)
    # also inside a range written in the summary, which the first pattern did not read at all
    assert not grounded("TCS_F004: EPS_BATT_T outside lim 0.00..39.0", W4_CITED, W4_TRIGGER)
    assert grounded("TCS_F004: EPS_BATT_T outside lim 0.00..40.0", W4_CITED, W4_TRIGGER)


def test_naming_rule_is_unchanged_and_the_procedure_agent_is_told_it():
    # EPS_BATT_T names a channel, not the subsystem: the summary needs the fault id or "TCS" as a word
    no_name = "EPS_BATT_T rose 18.2->41.4 C (lim 40.0); battery overtemperature, cause not shown"
    assert not grounded(no_name, W4_CITED, W4_TRIGGER)
    assert grounded("TCS: " + no_name, W4_CITED, W4_TRIGGER)
    assert "the trigger's fault id or its subsystem as a separate word" in PROCEDURE_SYSTEM
    assert "every name and every number in it must appear in the cited lines" in PROCEDURE_SYSTEM
