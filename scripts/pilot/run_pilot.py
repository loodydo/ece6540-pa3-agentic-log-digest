"""Start one model's server from its start script, run the pilot steps against it, stop the server.

    python scripts/pilot/run_pilot.py 4b [--port 8081] [--steps G C C60 A B D T] [--seeds 1 2 3]

Steps (run in the order given; default C C60 A B D):
  C, A, B, D   pilot.py variants (13 windows: the canary and one per scenario template)
  C60          suite_c.py: variant C over the 60 suite windows, answers kept
  G            probe_grammar.py (step 1g)
  T            probe_tools.py (probe T)

2b, 4b, 9b  scripts/start-bonsai2-<size>.cmd: PrismML's card values for thinking mode as server
            defaults (temperature 1.0, top-p 0.95, top-k 20, min-p 0, presence penalty 1.0,
            repetition penalty 1.0), context 16384.  Runaway stop 8192 tokens per call.
27b         the owner's own %LLM_HOME%\\scripts\\start-bonsai2.cmd, unchanged (his thinking settings:
            temperature 1.0, top-p 0.95, top-k 20, min-p 0.05, presence penalty 0.75).  If it does
            not load with its own context size, it is started again with "-c 32768" appended on the
            command line.  Runaway stop 16384 tokens per call.

The three small models can run at the same time on different ports.  Speeds measured under
concurrent load are not comparable.  The server this script starts is always stopped at the end.
A step that fails does not stop the steps after it.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
LLM = Path(os.environ.get("LLM_HOME") or Path.home() / "llm")
LOGS = ROOT / "llama_server_logs"          # git-ignored: server logs carry local paths
MODELS = {"2b": "Ternary-Bonsai-2-2B-PQ2_0.gguf", "4b": "Ternary-Bonsai-2-4B-PQ2_0.gguf",
          "9b": "Ternary-Bonsai-2-9B-PQ2_0.gguf", "27b": "Ternary-Bonsai-2-27B-PQ2_0-MTP-dv64k.gguf"}
VARIANTS = ("C", "A", "B", "D")
SCRIPTS = {"C60": "scripts/pilot/suite_c.py", "G": "scripts/pilot/probe_grammar.py", "T": "scripts/pilot/probe_tools.py"}


def healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + "/health", timeout=2) as r:
            return json.loads(r.read()).get("status") == "ok"
    except Exception:  # noqa: BLE001
        return False


def start(script: Path, extra: list, log_name: str):
    log = open(LOGS / log_name, "w", encoding="utf-8", errors="replace")
    p = subprocess.Popen(["cmd", "/c", str(script), *extra], cwd=LOGS, stdout=log, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return p, log


def stop(p, log):
    subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
    try:
        p.wait(timeout=20)
    except subprocess.TimeoutExpired:
        pass
    log.close()


def wait_up(p, url: str, secs: int) -> bool:
    t0 = time.time()
    while time.time() - t0 < secs and p.poll() is None and not healthy(url):
        time.sleep(1)
    return healthy(url)


def plan(steps: list) -> list:
    """Group consecutive pilot variants into one pilot.py call; keep the given order."""
    out: list = []
    for s in steps:
        if s in VARIANTS and out and out[-1][0] == "pilot":
            out[-1][1].append(s)
        elif s in VARIANTS:
            out.append(("pilot", [s]))
        else:
            out.append((s, None))
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("size", choices=sorted(MODELS))
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--steps", nargs="+", default=["C", "C60", "A", "B", "D"], choices=[*VARIANTS, *SCRIPTS])
    ap.add_argument("--seeds", nargs="+", default=["1", "2", "3"])
    ap.add_argument("--label", help="results/pilot/<label> (default: the size); another label is a harness check")
    ap.add_argument("--windows", nargs="+", help="harness check: pilot.py window indexes instead of the 13")
    ap.add_argument("--suite-limit", help="harness check: first N suite windows in step C60")
    a = ap.parse_args()
    label = a.label or a.size
    url = f"http://127.0.0.1:{a.port}"
    LOGS.mkdir(exist_ok=True)
    if healthy(url):
        print(f"something already answers on {url}; not starting a second server")
        return 2
    big = a.size == "27b"
    script = (LLM / "scripts" / "start-bonsai2.cmd") if big else (ROOT / "scripts" / f"start-bonsai2-{a.size}.cmd")
    extra = ["--port", str(a.port)]
    used = f"{script.name} {' '.join(extra)}"
    log_name = f"pilot_{label}_{a.port}.server.log"
    print(f"[{time.strftime('%H:%M:%S')}] {a.size}: starting {used}", flush=True)
    p, log = start(script, extra, log_name)
    up = wait_up(p, url, 420)
    if not up and big:                      # the 104K context may not fit beside the desktop on this card
        stop(p, log)
        extra = ["-c", "32768", "--port", str(a.port)]
        used = f"{script.name} {' '.join(extra)}"
        print(f"[{time.strftime('%H:%M:%S')}] did not load as it is; starting {used}", flush=True)
        p, log = start(script, extra, log_name)
        up = wait_up(p, url, 420)
    worst = 0
    try:
        if not up:
            print("server did not come up; see", LOGS / log_name)
            return 3
        print(f"[{time.strftime('%H:%M:%S')}] server up: {used}", flush=True)
        out_dir = ROOT / "results" / "pilot" / label
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "server_start.txt").write_text(used + "\n", encoding="utf-8")
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        common = ["--server", url, "--model-file", str(LLM / "models" / MODELS[a.size]), "--label", label]
        cap = ["--max-tokens", "16384" if big else "8192"]
        for step, variants in plan(a.steps):
            if step == "pilot":
                cmd = [sys.executable, "scripts/pilot/pilot.py", *common, "--variants", *variants, "--seeds", *a.seeds, *cap]
                cmd += ["--windows", *a.windows] if a.windows else []
            elif step == "C60":
                cmd = [sys.executable, SCRIPTS[step], *common, "--baseline-label", f"{a.size}_pq2_0_gpu"]
                cmd += ["--limit", a.suite_limit] if a.suite_limit else []
            elif step == "T":
                cmd = [sys.executable, SCRIPTS[step], *common, "--seeds", *a.seeds, *cap]
            else:
                cmd = [sys.executable, SCRIPTS[step], *common, *cap]
            name = step if variants is None else "pilot " + " ".join(variants)
            print(f"[{time.strftime('%H:%M:%S')}] step {name}", flush=True)
            rc = subprocess.call(cmd, cwd=ROOT, env=env)
            print(f"[{time.strftime('%H:%M:%S')}] step {name}: exit code {rc}", flush=True)
            worst = max(worst, abs(rc))
            if not healthy(url):
                print(f"[{time.strftime('%H:%M:%S')}] the server stopped answering; remaining steps skipped", flush=True)
                return 4
        return worst
    finally:
        stop(p, log)
        time.sleep(1)
        print(f"[{time.strftime('%H:%M:%S')}] server stopped; port answering: {healthy(url)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
