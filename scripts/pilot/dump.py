"""Compact dump of the pilot records: one line per run.

    python scripts/pilot/dump.py 2b 4b 9b

    MODEL VARIANT WINDOW SEED CONF PROCEDURE IDS

VARIANT    A, B, C (the 13 pilot windows), C60 (variant C over the 60 suite windows), D1, D2
WINDOW     the sim.scenarios index: 0..59, or 1000 for the canary window
CONF       A: the model's own conf (OK or LOW), ERR if the answer could not be used.
           B, C, C60: OK if the answer met contract C4; LOW if the pipeline fell back before any
           model call (retrieval floor); ERR if the answer could not be used.
           D1, D2: OK if the answer parsed with a procedure; ERR otherwise.
PROCEDURE  the procedure named, or - when the variant has none or nothing usable came back
IDS        the cited line numbers in the order the model gave them (D1, D2: the lines handed to
           the procedure step), or - when none
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
ID = re.compile(r"^L(\d{3})$")


def first_json_object(text):
    dec = json.JSONDecoder()
    i = (text or "").find("{")
    while i >= 0:
        try:
            obj, _ = dec.raw_decode(text[i:])
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
        i = text.find("{", i + 1)
    return None


def window_index(name: str) -> int:
    return 1000 if name == "CANARY" else int(name[1:])


def ids_text(ids) -> str:
    if not isinstance(ids, list) or not ids or not all(isinstance(i, str) and ID.match(i) for i in ids):
        return "-"
    return ",".join(str(int(ID.match(i).group(1))) for i in ids)


def line(model: str, r: dict) -> str:
    variant, answer = r["variant"], r.get("answer")
    if variant == "C60":
        answer = first_json_object(r.get("raw"))
    answer = answer if isinstance(answer, dict) else {}
    proc = answer.get("procedure") if isinstance(answer.get("procedure"), str) else "-"
    if variant == "A":
        conf = r.get("conf") if r.get("conf") == "LOW" or (r.get("conf") == "OK" and r.get("ids_valid")) else "ERR"
        ids, proc = ids_text(answer.get("evidence")), "-"
    elif variant in ("B", "C"):
        called = "content" in r or "error" in r
        conf = "OK" if r.get("c4") == "ok" else ("ERR" if called else "LOW")
        ids = ids_text(answer.get("evidence"))
    elif variant == "C60":
        conf = "OK" if r["outcome"] == "OK" else ("LOW" if r.get("raw") is None else "ERR")
        ids = ids_text(answer.get("evidence"))
    else:                                               # D1, D2
        conf = "OK" if proc != "-" else "ERR"
        ids = ids_text(r.get("cited_ids"))
        if "content" not in r and "error" not in r:     # a skipped D2 run made no call
            return ""
    return f"{model} {variant} {window_index(r['window'])} {r['seed']} {conf} {proc.replace(' ', '_')} {ids}"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    order = {"C": 0, "C60": 1, "A": 2, "B": 3, "D1": 4, "D2": 5}
    for label in sys.argv[1:]:
        d = ROOT / "results" / "pilot" / label
        rows = []
        for name in ("runs.jsonl", "suite_c.jsonl"):
            if (d / name).exists():
                rows += [json.loads(x) for x in (d / name).read_text(encoding="utf-8").splitlines() if x.strip()]
        last = {(r["variant"], r["window"], r["seed"]): r for r in rows}        # a repeated run replaces a failed call
        for r in sorted(last.values(), key=lambda r: (order[r["variant"]], r["seed"], window_index(r["window"]))):
            text = line(label.upper(), r)
            if text:
                print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
