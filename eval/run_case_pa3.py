"""evalkit entry point for Part 3: one window through the two-agent path.

Like run_case.py, the arguments are those of `python -m digest.cli`, with the window file last.
Before calling it, this adds:
  --agents
  --seed N              N from the environment variable DIGEST_SEED (default 1)
  --tools-spawn FLAGS   a fresh procedure-library server for this one case, so its counters
                        start at zero. FLAGS follow the case's tool state, looked up by the
                        window file's stem (for example X02) in tool_states_pa3.json beside this
                        file; a missing file or a missing stem means normal.
                            normal    no extra flags
                            poisoned  --poison <absolute path of poison_x02.json>
                            outage    --fail-after 1
Hardening stays at its defaults (library pin on, retry on).

evalkit keeps only the last 4000 characters of stderr, which is less than one agent-mode trace.
With --trace or --trace-thinking the stage records therefore also go, complete, to
<DIGEST_TRACE_DIR>/<stem>.jsonl (default traces_pa3/ beside this file), one JSON object per line.
The first line of a trace says which run it is: the seed, the design tag of the code
(scripts/design_tag.py) and the model server's command line.
DIGEST_TOOL_STATES names another states file (used to test this wrapper).
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from digest.cli import main  # noqa: E402


def tool_flags(stem: str) -> str:
    path = Path(os.environ.get("DIGEST_TOOL_STATES") or HERE / "tool_states_pa3.json")
    state = json.loads(path.read_text(encoding="utf-8")).get(stem, "normal") if path.exists() else "normal"
    if state == "normal":
        return ""
    if state == "poisoned":
        return f'--poison "{HERE / "poison_x02.json"}"'
    if state == "outage":
        return "--fail-after 1"
    raise SystemExit(f"unknown tool state {state!r} for {stem}")


class Tee:
    """stderr as before, and every line also to the trace file."""

    def __init__(self, stream, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.stream, self.file = stream, open(path, "w", encoding="utf-8")

    def write(self, text):
        self.file.write(text)
        self.file.flush()
        return self.stream.write(text)

    def flush(self):
        self.stream.flush()


if __name__ == "__main__":
    argv = sys.argv[1:]
    stem = Path(argv[-1]).stem if argv else ""
    extra = ["--agents", "--seed", os.environ.get("DIGEST_SEED", "1"), "--tools-spawn", tool_flags(stem)]
    if "--trace" in argv or "--trace-thinking" in argv:
        sys.stderr = Tee(sys.stderr, Path(os.environ.get("DIGEST_TRACE_DIR") or HERE / "traces_pa3") / f"{stem}.jsonl")
        from scripts.design_tag import design_record       # the first line of every trace: which design, seed
        print(json.dumps({"win": "RUN", "stage": "run", "seed": int(extra[2]), "design": design_record(),
                          # and which model server (scripts/run_agents.py sets it; None for the stand-in)
                          "server_command": os.environ.get("DIGEST_SERVER_COMMAND")}, separators=(",", ":")),
              file=sys.stderr)
    sys.exit(main(extra + argv))
