"""Build the startup canary: a golden window and the digest the qualified model+runtime must
reproduce at startup. On the spacecraft it is generated on the ground with the exact flight
model file, runtime build and thread count; here it is generated with the reference model.

The check compares evidence ids and procedure, not summary text, so it tolerates benign
floating-point differences between builds but not a broken model. A canary qualified on a
real runtime also records that runtime's build and model file; the startup self-test then
accepts exactly that pair (configuration pinning).

    python -m sim.make_canary                                  # data/canary.json (reference model)
    python -m sim.make_canary --server http://127.0.0.1:8080 --model-file bonsai.gguf \
        --out canary_2b_q2_0.json                              # qualify a real model + runtime
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from digest.infer import ReferenceBackend, ServerBackend
from digest.pipeline import Config, Pipeline
from sim.scenarios import make_window


def sha256(path: str) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()
    except OSError:
        return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", help="llama-server URL: qualify the canary on the real model")
    ap.add_argument("--model-file", help="GGUF served by llama-server (for its prism.* metadata)")
    ap.add_argument("--out", help="file name in data/ (default canary.json, or canary_server.json with --server)")
    ap.add_argument("--integrity", action="store_true",
                    help="Part 3: store the raw answer of the greedy single call, whatever it says. The startup "
                         "self-test then checks that the same call reproduces that text exactly, which proves "
                         "the runtime and the model file, not the model's ability.")
    args = ap.parse_args()

    window, truth = make_window(1000)            # outside the 60-window suite and the eval set
    window["window_id"] = "CANARY"
    if args.server:
        backend = ServerBackend(args.server, model_file=args.model_file)
        cfg, name = Config(startup_selftest=False, budget_tokenizer="server"), "canary_server.json"
    else:
        backend, cfg, name = ReferenceBackend(), Config(startup_selftest=False), "canary.json"
    if args.integrity:
        answer = Pipeline(cfg, backend, server_url=args.server).canary_answer(window)
        if answer is None:
            sys.exit("the canary call did not finish with 'stop': no integrity record written")
        name = name.replace(".json", "_integrity.json")
        out = {"note": "Startup integrity canary: the greedy single call on this window must reproduce 'answer'.",
               "kind": "integrity_v1", "window": window,
               "expect": {"answer": answer, "answer_sha256": hashlib.sha256(answer.encode("utf-8")).hexdigest()}}
    else:
        d = Pipeline(cfg, backend, server_url=args.server).run(window)
        if not (d["conf"] == "OK" and d["proc"] == truth["procedure"]):
            sys.exit(f"model does not pass the canary window, not qualified: {d}")
        out = {"note": __doc__.strip().splitlines()[0], "window": window,
               "expect": {"evidence": [e["id"] for e in d["evidence"]], "procedure": d["proc"]}}
    if args.server:
        out["runtime"] = {"build_info": backend.build_info, "model_file": backend.model_file_name,
                          "model_sha256": sha256(args.model_file) if args.model_file else None}
    path = Path(__file__).resolve().parent.parent / "data" / (args.out or name)
    path.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print("canary:", truth["template"], out["expect"], out.get("runtime", ""),
          f"{path.stat().st_size // 1024} KB ->", path.name)
