"""Show why a served model's startup canary digest fails the hardened gates (diagnostic only).

    python scripts/diag_canary.py --server http://127.0.0.1:8080 --model-file models/<bonsai>.gguf

Rebuilds the canary window exactly as sim.make_canary does, runs it through the hardened
pipeline (self-test off, the server's own tokenizer), and prints the model's raw answer, the
lines it cited, each gate's result, and which summary identifiers or numbers no cited line
contains. It wraps two functions in this process only: no code or data file changes.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import digest.pipeline as P  # noqa: E402
from digest.infer import ServerBackend  # noqa: E402
from digest.policy import IDENT, NUMBER  # noqa: E402
from sim.scenarios import make_window  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--server", required=True, help="llama-server URL")
    ap.add_argument("--model-file", help="GGUF the server loaded")
    a = ap.parse_args()

    window, truth = make_window(1000)            # the canary window, as in sim.make_canary
    window["window_id"] = "CANARY"
    seen = {}
    real_gates = P.gates

    def spy_gates(draft, prompt, ctx, cfg):
        g = real_gates(draft, prompt, ctx, cfg)
        seen.update(draft=draft, gates=g, trigger=ctx.trigger)
        return g

    P.gates = spy_gates
    backend = ServerBackend(a.server, model_file=a.model_file)
    real_generate = backend.generate

    def spy_generate(prompt):
        raw = real_generate(prompt)
        seen["raw"] = raw.text
        return raw

    backend.generate = spy_generate
    out = P.Pipeline(P.Config(startup_selftest=False, budget_tokenizer="server"), backend,
                     server_url=a.server).run(window)

    print("model:", backend.model_file_name, "| runtime:", backend.build_info)
    print("truth procedure:", truth["procedure"])
    print("raw answer:", seen.get("raw"))
    draft = seen.get("draft")
    if draft:
        cited = " ".join(e["text"] for e in draft["evidence"])
        have = {float(x) for x in NUMBER.findall(cited)}
        trig = seen["trigger"]
        print("cited lines:", [f'{e["id"]} {e["text"]}' for e in draft["evidence"]])
        print("gates:", seen["gates"])
        print("summary identifiers not in cited lines:", [i for i in IDENT.findall(draft["summary"]) if i not in cited])
        print("summary numbers not in cited lines:", [x for x in NUMBER.findall(draft["summary"]) if float(x) not in have])
        print("summary names fault id or subsystem:",
              trig["fault_id"] in draft["summary"] or re.search(rf"\b{trig['subsystem']}\b", draft["summary"]) is not None)
    print("final output:", json.dumps({k: out[k] for k in ("conf", "why", "proc") if k in out}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
