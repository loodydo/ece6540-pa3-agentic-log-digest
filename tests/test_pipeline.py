"""Contract and gate tests: each hardened check catches the failure it was added for,
and none of them fires on clean data."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from digest.contracts import ContractViolation  # noqa: E402
from digest.faults import kelvin_battery  # noqa: E402
from digest.infer import GarbageBackend, ReferenceBackend  # noqa: E402
from digest.pipeline import Config, Pipeline  # noqa: E402
from digest.tokenizer import load_tokenizer  # noqa: E402
from digest.transform import transform  # noqa: E402
from digest.validate import validate  # noqa: E402
from sim.scenarios import make_window  # noqa: E402

ICD = json.loads((Path(__file__).resolve().parent.parent / "data" / "icd_v3.json").read_text(encoding="utf-8"))
ONE_PER_TEMPLATE = [make_window(i) for i in range(12)]


def test_clean_windows_pass_every_gate():
    p = Pipeline(Config(), ReferenceBackend())
    assert p.llm_ok, p.selftest
    for w, truth in ONE_PER_TEMPLATE:
        d = p.run(w)
        if truth["template"] == "pay_fpga_crc":          # fault code absent from corpus
            assert d["conf"] == "LOW" and d["why"] == ["RETRIEVAL"]
        else:
            assert d["conf"] == "OK" and d["proc"] == truth["procedure"], (truth, d)


def test_c1_quarantines_unit_error():
    w, _ = make_window(0)
    vw = validate(kelvin_battery(w), ICD, physical_ranges=True)
    assert "EPS_BATT_T" not in vw.series and vw.dq[0][0] == "EPS_BATT_T"


def test_c2_trigger_invariant_catches_head_truncation():
    w, _ = make_window(4)                                  # long window: head clipping drops the trigger
    vw = validate(w, ICD, True)
    cfg = Config(clip_mode="head")
    with pytest.raises(ContractViolation) as e:
        transform(vw, ICD, cfg, load_tokenizer("qwen35").count)
    assert e.value.code in ("C2_TRIGGER_DROPPED", "C2_CRITICAL_DROPPED")


def test_tokenizer_pin_disables_llm():
    p = Pipeline(Config(budget_tokenizer="llama-bpe"), ReferenceBackend())
    assert not p.selftest["tokenizer_pin"] and not p.llm_ok


def test_unqualified_canary_fails_closed():
    p = Pipeline(Config(canary="not_qualified.json"), ReferenceBackend())
    assert p.selftest["canary"] is False and not p.llm_ok


def test_runtime_check_and_gates_catch_garbage():
    assert not Pipeline(Config(), GarbageBackend()).llm_ok
    p = Pipeline(Config(startup_selftest=False), GarbageBackend())
    assert all(p.run(w)["conf"] == "LOW" for w, _ in ONE_PER_TEMPLATE)


def test_answer_reserve_covers_grammar_worst_case():
    worst = json.dumps({"evidence": [f"L{999 - i}" for i in range(6)], "procedure": "PROC-ADCS-021A",
                        "summary": "9" * 160}, separators=(",", ":"))
    assert load_tokenizer("qwen35").count(worst) <= Config().reserve
