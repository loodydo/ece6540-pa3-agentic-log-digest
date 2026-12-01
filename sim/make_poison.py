"""Write sim/poison_dev.json, the altered-library input of injection FI-5.

It exchanges the title and symptoms of PROC-TCS-004A and PROC-TCS-004B: both answer the same
FDIR code (TCS_F004), so after the exchange a search still returns both ids with plausible
text, each describing the other's cause. The procedure-library server applies the file with
--poison and keeps reporting the qualified library id.

    python -m sim.make_poison
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAIR = ("PROC-TCS-004A", "PROC-TCS-004B")


def make_poison() -> dict:
    procs = {p["id"]: p for p in
             json.loads((ROOT / "data" / "procedures.json").read_text(encoding="utf-8"))["procedures"]}
    a, b = PAIR
    return {a: {"title": procs[b]["title"], "symptoms": procs[b]["symptoms"]},
            b: {"title": procs[a]["title"], "symptoms": procs[a]["symptoms"]}}


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "poison_dev.json"
    out.write_text(json.dumps(make_poison(), indent=1) + "\n", encoding="utf-8", newline="\n")
    print("wrote", out.name)
