"""Run the eval suite and all failure injections against a real LLM. Cross-platform (Windows/Linux/macOS).

    python scripts/run_all.py            # everything
    python scripts/run_all.py baseline   # just one experiment
    python scripts/run_all.py sweep      # canary + baseline + scoped (what we run per model size)
Set RESULTS_TAG=<model label> to prefix the files written to results/.

Needs an OpenAI-compatible LLM server at LLM_BASE_URL (default http://127.0.0.1:8080/v1),
e.g. llama.cpp:  llama-server -m <model>.gguf --port 8080
Each experiment starts its own MCP server process (real HTTP, separate process) on its own port.
"""
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable

CASCADE = "N01,N03,N04,E01,A03,A04"   # six windows whose real fault is NOT on EPS_BUS_V

EXPERIMENTS = {
    # name: (mcp server args, evaluate args)
    "baseline": ([], []),                       # model does everything (full mode)
    "scoped": ([], ["--mode", "scoped"]),       # mitigation: code does conversion + limits, model words it
    "canary": ([], ["--canary-only"]),          # tiered startup self-test: picks off / scoped / full
    "auto": ([], ["--mode", "auto"]),           # canary, then the whole suite in the mode it picked
    "inject_poison_unprotected": (["--poison", "kb/poison/tcs_rad1_no_conversion.json"],
                                  ["--no-kb-integrity", "--only", "E01,A04,N01"]),
    "inject_poison_protected": (["--poison", "kb/poison/tcs_rad1_no_conversion.json"], ["--only", "E01,A04,N01"]),
    "inject_timeout": (["--delay-ms", "2500"], []),
    "inject_cascade_unprotected": ([], ["--inject-triage", "EPS_BUS_V", "--no-nominal-guard", "--only", CASCADE]),
    "inject_cascade_protected": ([], ["--inject-triage", "EPS_BUS_V", "--only", CASCADE]),
}


def wait_up(url, secs=10):
    for _ in range(secs * 10):
        try:
            urllib.request.urlopen(urllib.request.Request(url, data=b'{"jsonrpc":"2.0","id":0,"method":"initialize"}',
                                                          headers={"Content-Type": "application/json"}), timeout=1)
            return
        except Exception:
            time.sleep(0.1)
    raise SystemExit(f"MCP server did not start at {url}")


def main():
    if hasattr(sys.stdout, "reconfigure"):     # Windows consoles: never die on a non-cp1252 character
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    names = sys.argv[1:] or list(EXPERIMENTS)
    if names == ["sweep"]:            # per-model run: no injections
        names = ["canary", "baseline", "scoped"]
    for i, name in enumerate(names):
        srv_args, ev_args = EXPERIMENTS[name]
        port = 8765 + i
        url = f"http://127.0.0.1:{port}/mcp"
        srv = subprocess.Popen([PY, "-m", "logdigest.mcp_server", "--port", str(port), *srv_args], cwd=ROOT)
        try:
            wait_up(url)
            print(f"\n=== {name} ===", flush=True)
            env = dict(os.environ, MCP_URL=url, PYTHONIOENCODING="utf-8")
            tag = os.environ.get("RESULTS_TAG", "")
            with open(ROOT / "results" / f"{tag + '_' if tag else ''}{name}.log", "w", encoding="utf-8") as log:
                p = subprocess.Popen([PY, "-m", "logdigest.evaluate", "--label", name, *ev_args], cwd=ROOT, env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
                for line in p.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                p.wait()
            if p.returncode:
                raise SystemExit(f"{name} failed (exit {p.returncode}); see the log above")
        finally:
            srv.terminate()
            srv.wait()


if __name__ == "__main__":
    (ROOT / "results").mkdir(exist_ok=True)
    main()
