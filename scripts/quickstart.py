"""Quick start without a model: the two-agent path end to end with the rule-based stand-in.

    python scripts/quickstart.py

Starts the procedure-library server on a free local port, runs three development windows
through the stand-in agents (Evidence, hand-off, Procedure with real tool calls over HTTP),
prints each digest with the tool calls that were made, and stops the server.

STAND-IN: the agents here are rules, not a model. This shows the path and its contracts, not
what a model can do.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from digest.infer import ReferenceBackend  # noqa: E402
from digest.pipeline import Config, Pipeline  # noqa: E402
from proclib.spawn import spawn  # noqa: E402
from sim.scenarios import make_window  # noqa: E402

WINDOWS = (0, 4, 11)        # a power fault, a thermal fault, and a fault code the library does not know


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    with spawn("") as tools:
        print(tools.banner)
        pipe = Pipeline(Config(agents=True, tools_url=tools.url), ReferenceBackend())
        print(f"agents: {pipe.model.name}; startup self-test {pipe.selftest}\n")
        for i in WINDOWS:
            window, truth = make_window(i)
            n0 = len(pipe.obs.records)
            digest = pipe.run(window)
            calls = [(r["stage"], c) for r in pipe.obs.records[n0:] for c in r.get("tool_calls", [])]
            print(f"window {i} ({truth['template']}, true procedure {truth['procedure']})")
            for stage, c in calls:
                args = json.dumps(c["arguments"], separators=(",", ":"))
                print(f"  tool call by {'code' if stage == 'represent' else 'the Procedure agent'}: {c['name']} "
                      f"{args[:90]}{'...' if len(args) > 90 else ''} -> ok={c['ok']}, attempt {c['attempt']}, {c['ms']} ms")
            print("  " + json.dumps(digest, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
