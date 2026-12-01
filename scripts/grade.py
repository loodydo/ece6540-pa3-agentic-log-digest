#!/usr/bin/env python3
"""Run the Part 3 system (two agents on Bonsai 2 27B and the procedure-library tool server).

    python scripts/grade.py run                      three example events, with a readable transcript of each
    python scripts/grade.py run --input FILE.json    your own event window
    python scripts/grade.py run --full               also the fault injections and the evaluation
    python scripts/grade.py show                     our recorded results (results/RESULTS.md); runs nothing

`run` does everything in one go:
  1. if the model file or llama-server is missing, it downloads them (scripts/fetch_large_files.py:
     7.2 GB and about 0.65 GB) into models/ and tools/llama-prism/;
  2. it starts llama-server with the flags of our own runs and waits until it answers;
  3. it checks that the server keeps a per-request thinking budget, which the token budget of the
     system depends on;
  4. it runs the start-up check. Our record (data/canary_27b_pq2_0_gpu.json) is pinned to our
     build and model file, so on another machine the check is qualified once for that machine
     into data/canary_27b_local.json, and only if the model answers the canary window correctly;
  5. it runs the events and prints, for each: what the Evidence agent cited, the hand-off, every
     tool call of the Procedure agent with the records the library returned, its answer, the
     gates, and what goes to the ground (the digest, or the raw-line fallback with its reason);
  6. it stops the server it started (also on Ctrl-C) and says where the outputs are.

Options of run:
  --input FILE.json   an event window in the format of examples/event_window.json
  --full              after the examples: the five fault-injection runs and the 23 evaluation cases
  --model PATH        a Bonsai 2 27B GGUF file you already have (nothing is downloaded for it)
  --server-bin PATH   a PrismML llama-server you already have
  --server-url URL    a llama-server that is already running; it is neither started nor stopped here
  --port N            port of the server this script starts (default 8080)
  --seed N            seed sent with every model call (default 1, as in our runs)
  --out DIR           output folder (default runs/<date>_<time>/)

A sampled model on other hardware does not repeat our answers word for word: expect the same
kind of outcome, not the same text.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import fetch_large_files as fetch  # noqa: E402
from scripts.design_tag import design_record  # noqa: E402
from scripts.run_agents import SERVER_FLAGS_27B  # noqa: E402
from scripts.transcript import transcript  # noqa: E402

DATA = ROOT / "data"
OUR_CANARY, LOCAL_CANARY = "canary_27b_pq2_0_gpu.json", "canary_27b_local.json"
EXAMPLES = (0, 3, 4)                    # development windows: a clear case, a NONE case, a cascading fault
BUDGET_PROBE = 40                       # thinking tokens allowed in the one probe request
# The fault-injection runs of results/RESULTS.md: name, options of scripts/run_agents_suite.py
INJECTIONS = (
    ("none__after", ["--windows", "5", "6", "7"]),
    ("FI5_library__before", ["--windows", "4", "5", "6", "7", "--fault", "FI5_library", "--mode", "before"]),
    ("FI5_library__after", ["--windows", "4", "5", "6", "7", "--fault", "FI5_library", "--mode", "after"]),
    ("FI6_tool_timeout__before", ["--windows", "0", "6", "--fault", "FI6_tool_timeout", "--mode", "before"]),
    ("FI6_tool_timeout__after", ["--windows", "0", "6", "--fault", "FI6_tool_timeout", "--mode", "after"]),
)
OUR_INJECTIONS = ROOT / "results" / "agents" / "27b_frozen3"
EVALUATIONS = (     # name, cases file, checks module, our recorded run
    ("new", "cases_pa3.jsonl", "checks_pa3.py", ROOT / "results" / "evaluation" / "27b_new_seed1"),
    ("locked", "cases.jsonl", "checks.py", ROOT / "results" / "evaluation" / "27b_locked_seed1"),
)


def say(text: str = "") -> None:
    print(text, flush=True)


def get_json(url: str, timeout: float = 5.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def healthy(url: str) -> bool:
    try:
        return get_json(url + "/health", 2).get("status") == "ok"
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------- files
def ensure_files(a) -> tuple:
    """(model file, llama-server binary); downloads what is missing. With --server-url no binary is needed."""
    model = Path(a.model) if a.model else fetch.MODELS / fetch.MODEL["name"]
    binary = Path(a.server_bin) if a.server_bin else fetch.find_server(fetch.TOOLS)
    for given, what in ((a.model, model), (a.server_bin, binary)):
        if given and not Path(given).is_file():
            sys.exit(f"{given}: no such file")
    need_model = not model.is_file() and not a.server_url
    need_server = binary is None and not a.server_url
    if need_model or need_server:
        assets = fetch.SERVER.get(fetch.platform_key(), [])
        say("Large files that are not here yet:")
        if need_model:
            say(f"  model file  {fetch.MODEL['name']}  {fetch.human(fetch.MODEL['size'])}  -> models/")
        if need_server:
            say(f"  llama-server (PrismML llama.cpp, release {fetch.SERVER_RELEASE})  "
                f"{fetch.human(sum(x['size'] for x in assets)) if assets else 'no prebuilt binary for this platform'}"
                "  -> tools/llama-prism/")
        say("Downloading them now with scripts/fetch_large_files.py (a partial download resumes; Ctrl-C stops it).")
        only = [] if need_model and need_server else ["--only", "model" if need_model else "server"]
        if subprocess.call([sys.executable, str(ROOT / "scripts" / "fetch_large_files.py"), *only], cwd=ROOT):
            sys.exit("The large files are not complete; see the messages above. Nothing was run.")
        binary = binary or fetch.find_server(fetch.TOOLS)
    return (model if model.is_file() else None), binary


# ---------------------------------------------------------------- the model server
class Server:
    """llama-server started with the flags of our runs; stopped by stop()."""

    def __init__(self, binary: Path, model: Path, port: int, log_path: Path):
        self.url = f"http://127.0.0.1:{port}"
        if healthy(self.url):
            sys.exit(f"Something already answers on {self.url}. Stop it, pick another --port, or pass --server-url {self.url}")
        self.command = [str(binary), "-m", str(model), "--alias", "bonsai-2-27b", *SERVER_FLAGS_27B,
                        "--host", "127.0.0.1", "--port", str(port)]
        self.shown = " ".join([binary.name, "-m", model.name, *self.command[3:]])
        libs = sorted({str(p.parent) for pat in ("*.dll", "*.so", "*.so.*") for p in fetch.TOOLS.rglob(pat)}
                      ) if fetch.TOOLS.is_dir() else []
        env = dict(os.environ)
        var = "PATH" if platform.system() == "Windows" else "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join([str(binary.parent), *libs, env.get(var, "")])   # the CUDA runtime beside the binary
        self.log_path = log_path
        self.log = open(log_path, "w", encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(self.command, cwd=binary.parent, env=env, stdout=self.log, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def wait(self, seconds: float = 900.0) -> None:
        t0, last = time.time(), 0.0
        while not healthy(self.url):
            if self.proc.poll() is not None:
                self.stop()
                tail = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
                sys.exit("llama-server stopped while loading the model (exit code %s). The end of its log:\n  %s\n"
                         "The 27B needs about 11 GB of GPU memory at context 32768." % (self.proc.returncode, "\n  ".join(tail)))
            if time.time() - t0 > seconds:
                self.stop()
                sys.exit(f"llama-server did not answer within {seconds:.0f} s; see {self.log_path}")
            if time.time() - last > 15:
                say(f"  loading the model ... {time.time() - t0:.0f} s")
                last = time.time()
            time.sleep(1)
        say(f"  llama-server answers after {time.time() - t0:.0f} s")

    def stop(self) -> None:
        if self.proc.poll() is None:
            if platform.system() == "Windows":
                subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"], capture_output=True)
            else:
                self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if not self.log.closed:
            self.log.close()


def budget_honoured(url: str) -> tuple:
    """One small request with a thinking budget of 40 tokens. (ok, sentence)."""
    from digest.llm import chat
    schema = {"type": "object", "properties": {"larger": {"type": "string", "maxLength": 12}, "difference": {"type": "integer"}},
              "required": ["larger", "difference"], "additionalProperties": False}
    messages = [{"role": "user", "content": "Think step by step before you answer, and check the result a second way: "
                                            "which is larger, 17 * 23 or 19 * 21, and by how much? Reply with JSON."}]
    reply = chat(url, messages, schema, seed=1, think_cap=BUDGET_PROBE, answer_reserve=200, timeout=600)
    try:
        complete = isinstance(json.loads(reply.content), dict)
    except ValueError:
        complete = False
    ok = abs(reply.thinking_tokens - BUDGET_PROBE) <= 2 and reply.finish == "stop" and complete
    return ok, (f"asked for at most {BUDGET_PROBE} thinking tokens: the thinking ended after {reply.thinking_tokens}, "
                f"the answer is {'complete' if complete else 'NOT complete'} (finish \"{reply.finish}\")")


# ---------------------------------------------------------------- start-up check
def selftest(url: str, gguf, canary: str) -> dict:
    from digest.infer import ServerBackend
    from digest.pipeline import Config, Pipeline
    backend = ServerBackend(url, model_file=str(gguf) if gguf else None)
    return Pipeline(Config(budget_tokenizer="server", canary=canary), backend, server_url=url).selftest


def startup_check(url: str, gguf) -> str:
    """The canary record the pipeline will use. Qualifies data/canary_27b_local.json if ours does not fit."""
    checks = selftest(url, gguf, OUR_CANARY)
    if all(checks.values()):
        say(f"Start-up check: passed with our record {OUR_CANARY} (the build and model file of our runs).")
        return OUR_CANARY
    say(f"Start-up check with our record {OUR_CANARY}: {checks}. The record is pinned to our llama-server build and "
        "model file, so it does not pass on another runtime. That is its purpose.")
    if (DATA / LOCAL_CANARY).exists():
        checks = selftest(url, gguf, LOCAL_CANARY)
        if all(checks.values()):
            say(f"Start-up check: passed with {LOCAL_CANARY}, the record qualified on this machine earlier.")
            return LOCAL_CANARY
        say(f"The earlier local record {LOCAL_CANARY} does not fit this runtime either ({checks}); qualifying again.")
    say("Qualifying this runtime: the greedy single call on the canary window must name the right procedure. "
        "If it does, its answer becomes the start-up check for this build and model file.")
    cmd = [sys.executable, "-m", "sim.make_canary", "--server", url, "--out", LOCAL_CANARY]
    if gguf:
        cmd += ["--model-file", str(gguf)]
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    say("  " + (out.stdout.strip() or out.stderr.strip())[-400:].replace("\n", "\n  "))
    if out.returncode == 0:
        checks = selftest(url, gguf, LOCAL_CANARY)
        say(f"Start-up check with the new record data/{LOCAL_CANARY}: {checks}")
        if all(checks.values()):
            return LOCAL_CANARY
    say("NOT QUALIFIED. The system fails closed: without a passed start-up check no model call is made and every "
        "event is answered with the raw lines. The run goes on so that you can see that.")
    return LOCAL_CANARY


# ---------------------------------------------------------------- events
def run_events(url: str, gguf, canary: str, events: list, seed: int, n_ctx: int, out: Path, shown: str) -> list:
    """The events through the two agents on the model server at url, with a tool server started here."""
    from digest.infer import ServerBackend
    from digest.observe import Observer
    from digest.pipeline import Config, Pipeline
    from proclib.spawn import spawn
    tools = spawn("")
    try:
        cfg = Config(agents=True, seed=seed, tools_url=tools.url, n_ctx_agents=n_ctx)
        cfg.budget_tokenizer, cfg.canary = "server", canary
        pipe = Pipeline(cfg, ServerBackend(url, model_file=str(gguf) if gguf else None), Observer(), server_url=url)
        say(f"Pipeline ready: self-test {pipe.selftest}, model calls enabled: {pipe.llm_ok}. Tool server: {tools.banner}")
        return events_through(pipe, events, seed, out, shown)
    finally:
        tools.stop()


def events_through(pipe, events: list, seed: int, out: Path, shown: str) -> list:
    """events: (name, window, true procedure or None). Prints a transcript of each and writes the records."""
    design, rows, obs = design_record(), [], pipe.obs
    with (out / "events.jsonl").open("w", encoding="utf-8") as log:
        for name, window, truth in events:
            say()
            say("=" * 100)
            say(f"Running event {name} ... (two to three minutes on a 16 GB laptop GPU)")
            n0, t0 = len(obs.records), time.perf_counter()
            try:
                digest = pipe.run(window)
            except Exception as e:  # noqa: BLE001  (an input the pipeline's own fail-safe does not cover)
                say(f"The pipeline could not process this input: {type(e).__name__}: {e}")
                rows.append({"event": name, "truth_procedure": truth, "seed": seed, "design": design, "server_command": shown,
                             "outcome": "ERROR", "why": [type(e).__name__], "proc": None, "seconds": None, "generated": None,
                             "model_calls": None, "forced_calls": None, "digest": None, "trace": obs.records[n0:]})
                continue
            seconds = round(time.perf_counter() - t0, 1)
            trace = obs.records[n0:]
            text = transcript(trace, window, truth, digest)
            say(text)
            budget = {r["stage"]: r for r in trace}.get("budget", {})
            row = {"event": name, "truth_procedure": truth, "seed": seed, "design": design, "server_command": shown,
                   "outcome": digest["conf"], "why": digest.get("why", []), "proc": digest.get("proc"),
                   "seconds": seconds, "generated": budget.get("generated"), "model_calls": budget.get("model_calls"),
                   "forced_calls": budget.get("forced_calls"), "digest": digest, "trace": trace}
            rows.append(row)
            log.write(json.dumps(row, separators=(",", ":"), default=str) + "\n")
            log.flush()
            (out / f"{name}.transcript.txt").write_text(text + "\n", encoding="utf-8")
            (out / f"{name}.digest.json").write_text(json.dumps(digest, indent=1) + "\n", encoding="utf-8")
    return rows


def verdict(row: dict) -> str:
    if row["outcome"] == "ERROR":
        return "nothing: the input could not be processed (" + ", ".join(row["why"]) + ")"
    if row["outcome"] != "OK":
        return "raw-line fallback (" + ", ".join(row["why"]) + ")"
    if row["truth_procedure"] is None:
        return f"digest, procedure {row['proc']}"
    return f"digest, procedure {row['proc']}: " + ("right" if row["proc"] == row["truth_procedure"] else
                                                   f"WRONG (true: {row['truth_procedure']})")


def summary(rows: list) -> None:
    say()
    say("| Event | True procedure | Sent to the ground | Model calls | Generated tokens | Answers forced at the cap | Seconds |")
    say("|---|---|---|---|---|---|---|")
    for r in rows:
        say(f"| {r['event']} | {r['truth_procedure'] or 'not known'} | {verdict(r)} | {r['model_calls']} | {r['generated']} "
            f"| {r['forced_calls']} | {r['seconds']} |")
    calls = [c for r in rows for t in r["trace"] if t["stage"] in ("evidence", "procedure")
             for c in ([t] if t["stage"] == "evidence" else t.get("model_calls", [])) if c.get("tokens")]
    tokens, ms = sum(c["tokens"] for c in calls), sum(c.get("ms", 0) for c in calls)
    if tokens and ms:
        ev = [c for c in calls if c.get("ms_decode")]           # the Evidence calls carry the server's decode time
        decode = (f" Generation alone: {sum(c['tokens'] for c in ev) / (sum(c['ms_decode'] for c in ev) / 1e3):.1f} tokens/s."
                  if ev else "")
        say(f"Speed: {tokens} tokens generated in {ms / 1e3:.0f} s of model calls, {tokens / (ms / 1e3):.1f} tokens/s "
            f"with prompt reading included.{decode}")


# ---------------------------------------------------------------- --full
def run_full(url: str, gguf, canary: str, seed: int, n_ctx: int, out: Path, shown: str) -> None:
    env = dict(os.environ, PYTHONIOENCODING="utf-8", DIGEST_SERVER_COMMAND=shown, DIGEST_SEED=str(seed),
               PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", ""))
    note = ("A sampled model on other hardware will differ somewhat from our run: compare the kind of outcome "
            "per condition, not single events.")
    say()
    say("=" * 100)
    say("FAULT INJECTIONS (five runs, 16 events).")
    for name, opts in INJECTIONS:
        folder = out / "injections" / name
        cmd = [sys.executable, "scripts/run_agents_suite.py", "--label", "grade", "--server", url, "--canary", canary,
               "--n-ctx-agents", str(n_ctx), "--seeds", str(seed), *opts, "--out", str(folder)]
        if gguf:
            cmd += ["--model-file", str(gguf)]
        say(f"\n--- {name}: {' '.join(cmd[1:])}")
        subprocess.call(cmd, cwd=ROOT, env=env)
        ours = OUR_INJECTIONS / name / "table.md"
        if ours.exists():
            say("Our recorded run of the same condition:")
            say("\n".join(ours.read_text(encoding="utf-8").splitlines()[2:]))
    say("\n" + note)

    options = (f"--server {url} --canary {canary} --n-ctx-agents {n_ctx} " + (f'--model-file "{gguf}" ' if gguf else ""))
    for name, cases, checks, ours in EVALUATIONS:
        say()
        say("=" * 100)
        say(f"EVALUATION, {name} cases (eval/{cases}).")
        run_evaluation(name, cases, checks, options, out, env,
                       f"grade.py --full: two-agent path on the server at {url}, canary record {canary}, seed {seed}.")
        if (ours / "results.md").exists():
            say("\nOur recorded run of the same cases:")
            say((ours / "results.md").read_text(encoding="utf-8").rstrip())
    say("\n" + note)


def run_evaluation(name: str, cases: str, checks: str, options: str, out: Path, env: dict, notes: str) -> Path | None:
    """One evalkit run of a cases file through eval/run_case_pa3.py with these options; prints its report.
    Returns the run folder. evalkit resolves the cases beside its config file, so a config is written
    into eval/ for the run and removed afterwards."""
    config = ROOT / "eval" / f"_grade_{name}.json"
    config.write_text(json.dumps({
        "notes": notes, "command": f'"{sys.executable}" run_case_pa3.py {options}--trace {{input}}',
        "cases": cases, "checks_module": checks, "timeout_s": 2400}, indent=2), encoding="utf-8")
    folder = out / f"evaluation_{name}"
    traces = folder / "traces"
    try:
        subprocess.call([sys.executable, "eval/evalkit.py", "run", "--config", str(config), "--out", str(folder)],
                        cwd=ROOT, env=dict(env, DIGEST_TRACE_DIR=str(traces)))
    finally:
        config.unlink(missing_ok=True)
    runs = sorted(p for p in folder.iterdir() if (p / "cases").is_dir()) if folder.is_dir() else []
    if not runs:
        return None
    say("\nPer case:")
    subprocess.call([sys.executable, "scripts/pa3_eval_report.py", str(runs[-1]), "--traces", str(traces)], cwd=ROOT, env=env)
    return runs[-1]


# ---------------------------------------------------------------- commands
def cmd_run(a) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out = Path(a.out) if a.out else ROOT / "runs" / time.strftime("%Y%m%d_%H%M%S")
    events = []
    if a.input:
        try:
            window = json.loads(Path(a.input).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            sys.exit(f"cannot read the event window {a.input}: {e}")
        name = str(window.get("window_id") or Path(a.input).stem) if isinstance(window, dict) else Path(a.input).stem
        events.append(("".join(c if c.isalnum() or c in "-_" else "_" for c in name) or "event", window, None))
    else:
        from sim.scenarios import make_window
        for i in EXAMPLES:
            window, truth = make_window(i)
            events.append((window["window_id"], window, truth["procedure"]))

    server = None
    try:
        model, binary = ensure_files(a)
        out.mkdir(parents=True, exist_ok=True)
        d = design_record()
        say(f"Design {d['tag']}, commit {d['commit']}. Seed {a.seed}.")
        if a.server_url:
            url, shown = a.server_url.rstrip("/"), f"(already running at {a.server_url})"
            if not healthy(url):
                sys.exit(f"no llama-server answers at {url}")
        else:
            say(f"Starting llama-server (log: {out / 'llama-server.log'})")
            server = Server(binary, model, a.port, out / "llama-server.log")
            url, shown = server.url, server.shown
            say("  " + shown)
            server.wait()
        props = get_json(url + "/props", 30)
        n_ctx = min(32768, int(props.get("default_generation_settings", {}).get("n_ctx") or 32768))
        say(f"llama-server build {props.get('build_info')}, model {Path(props.get('model_path') or '?').name}, context {n_ctx}"
            + ("" if n_ctx >= 32768 else "  (our runs used 32768; a long event may fall back with C3_CTX)"))
        ok, text = budget_honoured(url)
        say(f"Thinking budget: {text}.")
        if not ok:
            say("This llama-server does not keep a per-request thinking budget (thinking_budget_tokens). The system's "
                "token budget per event depends on it, so nothing is run. Use PrismML llama.cpp release "
                f"{fetch.SERVER_RELEASE} or later (scripts/fetch_large_files.py --only server).")
            return 4
        canary = startup_check(url, model)
        rows = run_events(url, model, canary, events, a.seed, n_ctx, out, shown)
        summary(rows)
        if a.full and not a.input:
            run_full(url, model, canary, a.seed, n_ctx, out, shown)
        say()
        say(f"Outputs: {out}")
        say("  events.jsonl            one record per event with every stage record (the trace)")
        say("  <event>.transcript.txt  the transcript printed above;  <event>.digest.json  what goes to the ground")
        if server:
            say("  llama-server.log        the model server's own log")
        say("Our own recorded runs of the same events: python scripts/grade.py show   (or results/RESULTS.md)")
        return 0
    except KeyboardInterrupt:
        say("\nInterrupted.")
        return 130
    finally:
        if server:
            server.stop()
            say(f"llama-server stopped (port answering: {healthy(server.url)}).")


def cmd_show(_a) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    path = ROOT / "results" / "RESULTS.md"
    if not path.exists():
        sys.exit("results/RESULTS.md is missing")
    print(path.read_text(encoding="utf-8"))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run the system on the real model", description=__doc__,
                         formatter_class=argparse.RawDescriptionHelpFormatter)
    run.add_argument("--input", metavar="FILE.json", help="your own event window instead of the three examples")
    run.add_argument("--full", action="store_true", help="also the fault injections and the evaluation")
    run.add_argument("--model", metavar="PATH", help="a Bonsai 2 27B GGUF file you already have")
    run.add_argument("--server-bin", metavar="PATH", help="a PrismML llama-server you already have")
    run.add_argument("--server-url", metavar="URL", help="a llama-server that is already running")
    run.add_argument("--port", type=int, default=8080)
    run.add_argument("--seed", type=int, default=1)
    run.add_argument("--out", metavar="DIR", help="output folder (default runs/<date>_<time>/)")
    run.set_defaults(fn=cmd_run)
    show = sub.add_parser("show", help="print our recorded results; runs nothing")
    show.set_defaults(fn=cmd_show)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
