"""Write the library pin: the qualified procedure library's id and one hash per procedure.

    python -m proclib.pin            # data/procedures.json -> data/procedures.pin.json

{"library": first 12 hex of the file's SHA-256,
 "records": {procedure id: first 16 hex of SHA-256 of id + "\\n" + title + "\\n" + symptoms}}

The flight side (digest/toolclient.py) checks every tool result against it, so a library that
was replaced, or edited in place under the same id, is refused before a model or a gate sees it.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from digest.toolclient import PIN_FILE, record_hash  # noqa: E402

DATA = ROOT / "data" / "procedures.json"


def make_pin(path: Path = DATA) -> dict:
    raw = path.read_bytes()
    procs = json.loads(raw.decode("utf-8"))["procedures"]
    return {"library": hashlib.sha256(raw).hexdigest()[:12],
            "records": {p["id"]: record_hash(p["id"], p["title"], p["symptoms"]) for p in procs}}


if __name__ == "__main__":
    pin = make_pin()
    PIN_FILE.write_text(json.dumps(pin, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"library {pin['library']}, {len(pin['records'])} records -> {PIN_FILE.name}")
