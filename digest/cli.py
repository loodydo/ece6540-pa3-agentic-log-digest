"""Run one fault window through the pipeline and print what the ground would receive.

    python -m digest.cli WINDOW.json                          # rule-based stand-in model
    python -m digest.cli WINDOW.json --server http://127.0.0.1:8080 --canary canary_2b_q2_0.json
    python -m digest.cli WINDOW.json --trace                  # stage records to stderr
    python -m digest.cli WINDOW.json --agents --tools-spawn ""    # two agents and a tool server (Part 3)

stdout is one line of JSON: the digest (conf "OK") or the raw-line fallback (conf "LOW",
with the reasons in "why"). The exit code is 0 whenever the pipeline produced either one,
so a fallback is reported in the output, not hidden in the exit code. Exit 2 means the
command itself could not run (missing file, unreachable server).

The startup self-test (tokenizer pin, runtime pin, canary) runs on every invocation, as it
would at every boot of the flight software, so a window is never digested by an
unqualified model.

--agents selects the two-agent path (digest/agents.py). It needs the procedure-library server:
--tools-url names a running one, --tools-spawn "FLAGS" starts one on a free local port for this
run and stops it afterwards. Without --server the agents are the rule-based stand-in.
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
        print(json.dumps({"win": win, "stage": stage, **self.extra, **fields}, default=str, separators=(",", ":")),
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
    ap.add_argument("--agents", action="store_true", help="two-agent path with the procedure-library tool server")
    ap.add_argument("--tools-url", help="procedure-library server (default http://127.0.0.1:8765/mcp)")
    ap.add_argument("--tools-spawn", metavar="FLAGS", help='start the procedure-library server for this run; FLAGS '
                                                           'are passed to it ("" for none)')
    ap.add_argument("--seed", type=int, default=0, help="seed sent with every sampled call (agents)")
    ap.add_argument("--deadline-s", type=float, help="seconds per event before the DEADLINE fallback (agents)")
    ap.add_argument("--n-ctx-agents", type=int, help="context of the agent-mode model server (default 16384)")
    ap.add_argument("--event-token-pool", type=int, help="generated tokens per event, all model calls (default 7000)")
    ap.add_argument("--procedure-reserve", type=int, help="tokens kept for the Procedure agent (default 2500)")
    ap.add_argument("--answer-reserve", type=int, help="tokens kept for each call's answer (default 200)")
    ap.add_argument("--trace-thinking", action="store_true", help="include thinking text in the stage records")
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
    tools = None
    try:
        if a.server:
            backend = ServerBackend(a.server, model_file=a.model_file)
            cfg.budget_tokenizer = "server"
            cfg.canary = a.canary or "canary_server.json"
        else:
            backend = ReferenceBackend()
            if a.canary:
                cfg.canary = a.canary
        if a.agents:
            cfg.agents, cfg.seed, cfg.trace_thinking = True, a.seed, a.trace_thinking
            for field, value in (("deadline_s", a.deadline_s), ("n_ctx_agents", a.n_ctx_agents),
                                 ("event_token_pool", a.event_token_pool), ("procedure_reserve", a.procedure_reserve),
                                 ("answer_reserve", a.answer_reserve), ("tools_url", a.tools_url)):
                if value is not None:
                    setattr(cfg, field, value)
            if a.tools_spawn is not None:
                from proclib.spawn import spawn
                tools = spawn(a.tools_spawn)
                cfg.tools_url = tools.url
    except OSError as e:                   # urllib errors are OSErrors
        print(json.dumps({"error": f"model server unreachable: {e}"}))
        return 2
    except RuntimeError as e:
        print(json.dumps({"error": str(e)}))
        return 2

    try:
        obs = _StderrObserver() if a.trace or a.trace_thinking else Observer()
        digest = Pipeline(cfg, backend, obs, server_url=a.server).run(window)
    except ValueError as e:                # a token budget that does not add up: refuse to start
        print(json.dumps({"error": str(e)}))
        return 2
    finally:
        if tools:
            tools.stop()
    print(json.dumps(digest, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
