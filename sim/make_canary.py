"""Build the startup canary: a golden window and the digest the qualified model+runtime must
reproduce at startup. On the spacecraft it is generated on the ground with the exact flight
model file, runtime build and thread count; here it is generated with the reference model.

The check compares evidence ids and procedure, not summary text, so it tolerates benign
floating-point differences between builds but not a broken model.

    python -m sim.make_canary                                  # data/canary.json (reference model)
    python -m sim.make_canary --server http://127.0.0.1:8080 [--model-file bonsai.gguf]
                                                               # data/canary_server.json (real model)
"""
import argparse
import json
import sys
from pathlib import Path

from digest.infer import ReferenceBackend, ServerBackend
from digest.pipeline import Config, Pipeline
from sim.scenarios import make_window

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", help="llama-server URL: qualify the canary on the real model")
    ap.add_argument("--model-file", help="GGUF served by llama-server (for its prism.* metadata)")
    args = ap.parse_args()

    window, truth = make_window(1000)            # outside the 60-window evaluation suite
    window["window_id"] = "CANARY"
    if args.server:
        backend = ServerBackend(args.server, model_file=args.model_file)
        cfg, name = Config(startup_selftest=False, budget_tokenizer="server"), "canary_server.json"
    else:
        backend, cfg, name = ReferenceBackend(), Config(startup_selftest=False), "canary.json"
    d = Pipeline(cfg, backend, server_url=args.server).run(window)
    if not (d["conf"] == "OK" and d["proc"] == truth["procedure"]):
        sys.exit(f"model does not pass the canary window, not qualified: {d}")
    out = {"note": __doc__.strip().splitlines()[0], "window": window,
           "expect": {"evidence": [e["id"] for e in d["evidence"]], "procedure": d["proc"]}}
    path = Path(__file__).resolve().parent.parent / "data" / name
    path.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print("canary:", truth["template"], out["expect"], f"{path.stat().st_size // 1024} KB ->", path.name)
