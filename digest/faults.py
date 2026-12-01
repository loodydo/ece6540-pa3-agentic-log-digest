"""Failure injections. Each one is a single, realistic change at one boundary.

  FI1_truncation  Transformation: a refactor replaces priority clipping with "keep the
                  first lines that fit" (head truncation).                     -> C2
  FI2_units       Input: EPS firmware starts reporting EPS_BATT_T in kelvin; icd_v3 still
                  says Celsius, and records carry no unit field.               -> C1
  FI3_tokenizer   Representation: the budgeter is configured with a Llama-3 BPE tokenizer
                  (groups digits by three) while Bonsai 2 uses a Qwen tokenizer (one token
                  per digit).                                                   -> C3
  FI4_runtime     Inference: Bonsai 2 Q2_0 served by a llama.cpp build older than b11555,
                  which loads the file and silently skips the Hadamard transform. -> C4
"""
from __future__ import annotations

import copy


def kelvin_battery(window: dict) -> dict:
    w = copy.deepcopy(window)
    for rec in w["telemetry"]:
        if rec["ch"] == "EPS_BATT_T":
            rec["v"] = round(rec["v"] + 273.15, 4)
    return w


FAULTS = {
    "none": {},
    "FI1_truncation": {"cfg": {"clip_mode": "head"}},
    "FI2_units": {"window": kelvin_battery},
    "FI3_tokenizer": {"cfg": {"budget_tokenizer": "llama-bpe"}},
    "FI4_runtime": {"backend": "garbage"},
}
