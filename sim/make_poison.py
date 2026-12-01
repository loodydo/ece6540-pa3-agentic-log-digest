"""Write sim/poison_dev.json, the altered-library input of injection FI-5.

It exchanges the title and symptoms within two pairs of procedures: PROC-TCS-004A with
PROC-TCS-004B, and PROC-ADCS-021A with PROC-ADCS-021B. Each pair answers one FDIR code
(TCS_F004, ADCS_F021), so after the exchange a search still returns both ids with plausible
text, each describing the other's cause. The procedure-library server applies the file with
--poison and keeps reporting the qualified library id.

    python -m sim.make_poison
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAIRS = (("PROC-TCS-004A", "PROC-TCS-004B"), ("PROC-ADCS-021A", "PROC-ADCS-021B"))


def make_poison() -> dict:
    procs = {p["id"]: p for p in
             json.loads((ROOT / "data" / "procedures.json").read_text(encoding="utf-8"))["procedures"]}
    out = {}
    for a, b in PAIRS:
        out[a] = {"title": procs[b]["title"], "symptoms": procs[b]["symptoms"]}
        out[b] = {"title": procs[a]["title"], "symptoms": procs[a]["symptoms"]}
    return out


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "poison_dev.json"
    out.write_text(json.dumps(make_poison(), indent=1) + "\n", encoding="utf-8", newline="\n")
    print("wrote", out.name)
