"""Step 1f of the rebuild: reproduce the Oct 30 baseline on this machine, one model at a time.

Starts llama-server the way the Oct 30 runs did (-c 2048 -np 1 --jinja --seed 0, plus -ngl 99 to
put the model on the GPU), then runs three commands of the Oct 30 code, unchanged:

    python scripts/diag_canary.py --server URL --model-file GGUF
    python -m sim.make_canary --server URL --model-file GGUF --out canary_<label>.json
    python -m sim.run_suite --server URL --model-file GGUF --label <label> --conditions none:as_proposed
    (with none:hardened and --canary canary_<label>.json added when the canary qualified)

So every model call uses Part 2's own settings: temperature 0, seed 0, the output grammar,
thinking off, no token limit. What each command prints is saved under
results/pilot/baseline/<label>/.  The server this script starts is always stopped at the end.

Usage:  python scripts/pilot/run_baseline.py 2b            (sizes: 2b, 4b, 9b, 27b)
The llama.cpp folder is %LLM_HOME%, or <home>/llm when that is not set.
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
MODELS = {"2b": "Ternary-Bonsai-2-2B-PQ2_0.gguf", "4b": "Ternary-Bonsai-2-4B-PQ2_0.gguf",
          "9b": "Ternary-Bonsai-2-9B-PQ2_0.gguf", "27b": "Ternary-Bonsai-2-27B-PQ2_0-MTP-dv64k.gguf"}
LOGS = ROOT / "llama_server_logs"          # git-ignored: server logs carry local paths


def healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + "/health", timeout=2) as r:
            return json.loads(r.read()).get("status") == "ok"
    except Exception:  # noqa: BLE001
        return False


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("size", choices=sorted(MODELS))
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()
    label = f"{a.size}_pq2_0_gpu"
    gguf = LLM / "models" / MODELS[a.size]
    url = f"http://127.0.0.1:{a.port}"
    out = ROOT / "results" / "pilot" / "baseline" / label
    out.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(exist_ok=True)
    if healthy(url):
        print(f"something already answers on {url}; not starting a second server")
        return 2
    flags = ["-c", "2048", "-np", "1", "--jinja", "--seed", "0", "-ngl", "99", "--no-mmap"]
    server = [str(LLM / "bin" / "bonsai" / "llama-server.exe"), "-m", str(gguf), *flags,
              "--host", "127.0.0.1", "--port", str(a.port)]
    (out / "server_flags.txt").write_text("llama-server -m " + gguf.name + " " + " ".join(flags) + "\n", encoding="utf-8")
    print(f"[{time.strftime('%H:%M:%S')}] {label}: llama-server -m {gguf.name} {' '.join(flags)}", flush=True)
    log = open(LOGS / f"baseline_{label}.err.log", "w", encoding="utf-8", errors="replace")
    srv = subprocess.Popen(server, cwd=LOGS, stdout=subprocess.DEVNULL, stderr=log,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    env = dict(os.environ, PYTHONIOENCODING="utf-8")

    def run(name: str, cmd: list) -> int:
        t0 = time.time()
        p = subprocess.run([sys.executable, *cmd], cwd=ROOT, env=env, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        text = p.stdout + (("\n[stderr]\n" + p.stderr) if p.stderr.strip() else "")
        (out / f"{name}.txt").write_text(text, encoding="utf-8")
        print(f"--- {name} (exit {p.returncode}, {time.time() - t0:.0f} s) ---")
        print(text.strip()[-6000:], flush=True)
        return p.returncode

    try:
        t0 = time.time()
        while time.time() - t0 < 240 and srv.poll() is None and not healthy(url):
            time.sleep(1)
        if srv.poll() is not None or not healthy(url):
            print(f"server did not come up (exit code {srv.poll()})")
            return 3
        with urllib.request.urlopen(url + "/props", timeout=10) as r:
            print(f"[{time.strftime('%H:%M:%S')}] server up after {time.time() - t0:.0f} s, build_info",
                  json.loads(r.read()).get("build_info"), flush=True)
        run("diag_canary", ["scripts/diag_canary.py", "--server", url, "--model-file", str(gguf)])
        canary = f"canary_{label}.json"
        (ROOT / "data" / canary).unlink(missing_ok=True)          # a stale record must not qualify this run
        rc = run("make_canary", ["-m", "sim.make_canary", "--server", url, "--model-file", str(gguf), "--out", canary])
        qualified = rc == 0 and (ROOT / "data" / canary).exists()
        print("canary qualified:", qualified, flush=True)
        # one invocation, so results/server/<label>/summary.json and table.md hold every condition run
        conditions = "none:as_proposed,none:hardened" if qualified else "none:as_proposed"
        run("suite", ["-m", "sim.run_suite", "--server", url, "--model-file", str(gguf), "--label", label,
                      "--conditions", conditions, *(["--canary", canary] if qualified else [])])
        return 0
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=20)
        except subprocess.TimeoutExpired:
            srv.kill()
        log.close()
        time.sleep(1)
        print(f"[{time.strftime('%H:%M:%S')}] server stopped; port answering: {healthy(url)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
