"""Run one fault window through the pipeline and print what the ground would receive.

    python -m digest.cli WINDOW.json                          # rule-based stand-in model
    python -m digest.cli WINDOW.json --server http://127.0.0.1:8080 --canary canary_2b_q2_0.json
    python -m digest.cli WINDOW.json --trace                  # stage records to stderr

stdout is one line of JSON: the digest (conf "OK") or the raw-line fallback (conf "LOW",
with the reasons in "why"). The exit code is 0 whenever the pipeline produced either one,
so a fallback is reported in the output, not hidden in the exit code. Exit 2 means the
command itself could not run (missing file, unreachable server).

The startup self-test (tokenizer pin, runtime pin, canary) runs on every invocation, as it
would at every boot of the flight software, so a window is never digested by an
unqualified model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .infer import ReferenceBackend, ServerBackend
from .observe import Observer
from .pipeline import Config, Pipeline


class _StderrObserver(Observer):
    def emit(self, win, stage, **fields):
        super().emit(win, stage, **fields)
        print(json.dumps({"win": win, "stage": stage, **fields}, default=str, separators=(",", ":")),
              file=sys.stderr)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m digest.cli", description=__doc__.splitlines()[0])
    ap.add_argument("window", help="fault window JSON file (contract window_v1)")
    ap.add_argument("--server", help="llama-server URL serving Bonsai 2; default: rule-based stand-in")
    ap.add_argument("--model-file", help="GGUF file the server loaded (for its prism.* metadata)")
    ap.add_argument("--canary", help="qualified canary file in data/ (default: canary.json, or "
                                     "canary_server.json with --server)")
    ap.add_argument("--design", choices=("hardened", "as_proposed"), default="hardened")
    ap.add_argument("--trace", action="store_true", help="print the per-stage records to stderr")
    a = ap.parse_args(argv)

    try:
        text = Path(a.window).read_text(encoding="utf-8")
    except OSError as e:
        print(json.dumps({"error": f"cannot read {a.window}: {e}"}))
        return 2
    try:
        window = json.loads(text)
    except json.JSONDecodeError:
        window = text                      # not JSON: contract C1 rejects it as the wrong type

    cfg = Config.as_proposed() if a.design == "as_proposed" else Config()
    try:
        if a.server:
            backend = ServerBackend(a.server, model_file=a.model_file)
            cfg.budget_tokenizer = "server"
            cfg.canary = a.canary or "canary_server.json"
        else:
            backend = ReferenceBackend()
            if a.canary:
                cfg.canary = a.canary
    except OSError as e:                   # urllib errors are OSErrors
        print(json.dumps({"error": f"model server unreachable: {e}"}))
        return 2

    obs = _StderrObserver() if a.trace else Observer()
    digest = Pipeline(cfg, backend, obs, server_url=a.server).run(window)
    print(json.dumps(digest, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
