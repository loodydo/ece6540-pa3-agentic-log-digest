"""Start one model's server, run the two-agent path against it, stop the server.

    python scripts/run_agents.py 4b --seeds 1 --windows 0 4 6 8 10 1000 --tools-spawn ""
    python scripts/run_agents.py 27b --fault FI6_tool_timeout --mode before

27b          llama-server started directly with the values of the owner's start script, context
             32768, one slot, no host prompt cache, and without the MTP drafter flags
             (SERVER_FLAGS_27B below). The command line goes into every run record.
2b, 4b, 9b   scripts/start-bonsai2-<size>.cmd: context 16384.
The token budget per event is the pipeline's (Config.event_token_pool, 7000 by default); the suite
runner's --event-token-pool, --procedure-reserve and --answer-reserve change it for a run.

    python scripts/run_agents.py 27b --exec python eval/evalkit.py run --config eval/eval_pa3_27b.json
    python scripts/run_agents.py 27b --model-card results/model_card_27b.json --exec

--exec COMMAND...   run COMMAND against the server instead of the suite runner ("python" in it
                    is this environment's). With nothing after --exec the server is only started
                    and stopped (useful with --model-card).
--model-card OUT    write scripts/model_card.py's JSON for the running server first
                    (--card-runs FILE adds measured speeds from a suite-runner record file).
--port N            another port than 8080.

Everything else after the size is passed to scripts/run_agents_suite.py, which also starts the
procedure-library server unless --tools-url is given. The startup self-test uses the Part 2
canary record of this model if this server passes it, otherwise an integrity record (made on
first use with `python -m sim.make_canary --integrity`); --canary FILE picks one explicitly.

The model server this script starts is always stopped at the end.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LLM = Path(os.environ.get("LLM_HOME") or Path.home() / "llm")
LOGS = ROOT / "llama_server_logs"          # git-ignored: server logs carry local paths
MODELS = {"2b": "Ternary-Bonsai-2-2B-PQ2_0.gguf", "4b": "Ternary-Bonsai-2-4B-PQ2_0.gguf",
          "9b": "Ternary-Bonsai-2-9B-PQ2_0.gguf", "27b": "Ternary-Bonsai-2-27B-PQ2_0-MTP-dv64k.gguf"}
# The 27B server: all layers on the GPU, one slot, context 32768, no host prompt cache, and as
# sampling defaults the owner's thinking-mode values (the client sends no sampling field).
# No speculative decoding: the MTP drafter merged into this model file is not used.
SERVER_FLAGS_27B = ["-ngl", "99", "-fa", "on", "-np", "1", "-c", "32768", "-ub", "1024", "--no-mmap", "--cache-ram", "0",
                    "--jinja", "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.05",
                    "--presence-penalty", "0.75"]


def healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + "/health", timeout=2) as r:
            return json.loads(r.read()).get("status") == "ok"
    except Exception:  # noqa: BLE001
        return False


SELFTEST = ("import json, sys; sys.path.insert(0, '.'); "
            "from digest.infer import ServerBackend; from digest.pipeline import Config, Pipeline; "
            "b = ServerBackend(sys.argv[1], model_file=sys.argv[2]); "
            "p = Pipeline(Config(budget_tokenizer='server', canary=sys.argv[3]), b, server_url=sys.argv[1]); "
            "print(json.dumps(p.selftest))")


def pick_canary(size: str, url: str, gguf: str, env: dict):
    """The canary record the startup self-test will use on this server. The Part 2 record
    (data/canary_<size>_pq2_0_gpu.json: evidence ids and procedure of the single call) if this
    server passes it; otherwise the integrity record (the greedy call's exact text), made here
    if it does not exist yet. Both self-test results are printed."""
    now = lambda: time.strftime("%H:%M:%S")  # noqa: E731
    part2 = f"canary_{size}_pq2_0_gpu.json"
    if (ROOT / "data" / part2).exists():
        out = subprocess.run([sys.executable, "-c", SELFTEST, url, gguf, part2], cwd=ROOT, env=env,
                             capture_output=True, text=True)
        checks = json.loads(out.stdout.strip().splitlines()[-1]) if out.returncode == 0 and out.stdout.strip() else {}
        print(f"[{now()}] self-test with the Part 2 canary {part2}: {checks or out.stderr.strip()[-300:]}", flush=True)
        if checks and all(checks.values()):
            return part2
    integrity = f"canary_{size}_integrity.json"
    if not (ROOT / "data" / integrity).exists():
        print(f"[{now()}] making {integrity} (the greedy single call on the canary window)", flush=True)
        if subprocess.call([sys.executable, "-m", "sim.make_canary", "--integrity", "--server", url,
                            "--model-file", gguf, "--out", integrity], cwd=ROOT, env=env):
            return None
    print(f"[{now()}] using the integrity canary {integrity}", flush=True)
    return integrity


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) < 2 or sys.argv[1] not in MODELS:
        print(__doc__)
        return 2
    size, rest = sys.argv[1], sys.argv[2:]
    port = 8080
    if "--port" in rest:
        k = rest.index("--port")
        port = int(rest[k + 1])
        del rest[k:k + 2]
    url = f"http://127.0.0.1:{port}"
    if healthy(url):
        print(f"something already answers on {url}; not starting a second server")
        return 2
    LOGS.mkdir(exist_ok=True)
    big = size == "27b"
    gguf = str(LLM / "models" / MODELS[size])
    if big:     # llama-server directly: the owner's start-script values without the MTP drafter flags
        launch = [str(LLM / "bin" / "bonsai" / "llama-server.exe"), "-m", gguf, "--alias", "bonsai-2-27b",
                  *SERVER_FLAGS_27B, "--host", "127.0.0.1", "--port", str(port)]
    else:
        launch = ["cmd", "/c", str(ROOT / "scripts" / f"start-bonsai2-{size}.cmd"), "--port", str(port)]
    shown = " ".join(launch).replace(str(LLM), "%LLM_HOME%").replace(str(ROOT), ".")
    log = open(LOGS / f"agents_{size}_{port}.server.log", "w", encoding="utf-8", errors="replace")
    print(f"[{time.strftime('%H:%M:%S')}] starting {shown}", flush=True)
    server = subprocess.Popen(launch, cwd=LOGS, stdout=log,
                              stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        t0 = time.time()
        while time.time() - t0 < 420 and server.poll() is None and not healthy(url):
            time.sleep(1)
        if not healthy(url):
            print("the model server did not come up; see", log.name)
            return 3
        print(f"[{time.strftime('%H:%M:%S')}] model server up after {time.time() - t0:.0f} s", flush=True)
        env = dict(os.environ, PYTHONIOENCODING="utf-8",        # "python" in a child command is this environment's
                   PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", ""),
                   DIGEST_SERVER_COMMAND=shown)                 # written into every run record
        if "--model-card" in rest:              # model card data, taken from the running server
            k = rest.index("--model-card")
            card = [sys.executable, "scripts/model_card.py", "--server", url, "--model-file", gguf, "--out", rest[k + 1]]
            del rest[k:k + 2]
            if "--card-runs" in rest:
                k = rest.index("--card-runs")
                card += ["--runs", rest[k + 1]]
                del rest[k:k + 2]
            subprocess.call(card, cwd=ROOT, env=env)
        if "--exec" in rest:                    # run another command against this server instead of the suite runner
            k = rest.index("--exec")
            command, rest = rest[k + 1:], rest[:k]
            print(f"[{time.strftime('%H:%M:%S')}] {' '.join(command)}", flush=True)
            rc = subprocess.call(command, cwd=ROOT, env=env) if command else 0
            print(f"[{time.strftime('%H:%M:%S')}] command exit code {rc}", flush=True)
            return rc
        if "--canary" in rest:
            k = rest.index("--canary")
            canary = rest[k + 1]
            del rest[k:k + 2]
        else:
            canary = pick_canary(size, url, gguf, env)
            if canary is None:
                return 4
        cmd = [sys.executable, "scripts/run_agents_suite.py", "--server", url, "--model-file", gguf, "--canary", canary,
               "--n-ctx-agents", "32768" if big else "16384"]
        if "--label" not in rest:
            cmd += ["--label", size]
        rc = subprocess.call(cmd + rest, cwd=ROOT, env=env)
        print(f"[{time.strftime('%H:%M:%S')}] run_agents_suite exit code {rc}", flush=True)
        return rc
    finally:
        subprocess.run(["taskkill", "/PID", str(server.pid), "/T", "/F"], capture_output=True)
        log.close()
        time.sleep(1)
        print(f"[{time.strftime('%H:%M:%S')}] model server stopped; port answering: {healthy(url)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
