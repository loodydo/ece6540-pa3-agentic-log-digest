# Agentic Log Digest (ECE 6540 AI Architecture, Project Part 3)

## For the grader

**What it does.** A spacecraft fault event goes in: the telemetry and log lines around a fault
trigger. A digest of at most 1024 bytes for the ground comes out: the log lines that explain the
fault, the matching procedure from a procedure library, and a one-sentence summary. Two agents
on a local model (Bonsai 2 27B) produce it: the Evidence agent cites lines, code hands exactly
those lines to the Procedure agent, and the Procedure agent looks procedures up on a tool server
(MCP: JSON-RPC over HTTP). If any contract or gate fails, the raw log lines go down instead,
with a reason code.

**You need:** an NVIDIA GPU with at least 16 GB, Python 3.10 or newer, about 9 GB of disk, and
internet for the first run.

**Run it** (Windows shown; on Linux activate with `source .venv/bin/activate`):

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    python scripts/grade.py run

**What that one command does and prints:**
1. First run only: it lists the large files that are missing and downloads them, the model
   (7.2 GB, Hugging Face `prism-ml`) into `models/` and PrismML's llama.cpp server (0.65 GB,
   GitHub) into `tools/`. Nothing is installed. A stopped download resumes on the next run.
   On our slow connection this took about 50 minutes.
2. It starts the model server, checks that the server keeps a thinking budget per request,
   and runs the start-up check (see "Our runs and yours" below).
3. It runs three example events (two to three minutes each on our 16 GB laptop GPU). For each
   it prints what the Evidence agent cited, the hand-off, every tool call of the Procedure
   agent with the records the library returned, its answer, the gates, and what goes to the
   ground: the digest, or the raw-line fallback with its reason.
4. It prints a summary table, stops the server, and says where the outputs are:
   `runs/<date>_<time>/` (one record per event with every stage record, the transcripts, the
   digests and the server's log).

**Your own input:** `python scripts/grade.py run --input examples/event_window.json`. An event
window is one JSON file in that format (trigger, telemetry samples, log lines).

**More:** `python scripts/grade.py run --full` also runs the five fault-injection runs and the
23 evaluation cases, and prints each table next to ours. About an hour and a quarter on our GPU.

**Without running anything:** `results/RESULTS.md` has our tables, the exact commands, and three
complete transcripts (`python scripts/grade.py show` prints it). The stage records behind every
number are in `results/agents/*/*/runs.jsonl` and `results/evaluation/*/traces/`.

**Tests:** `python -m pytest -q` checks the plumbing without a model; it is not the system.

## Our runs and yours

- **Model file.** Our runs used the public PQ2_0 weights of Bonsai 2 27B. `grade.py` downloads
  the public file `Ternary-Bonsai-2-27B-PQ2_0.gguf` (7,206,168,928 bytes; the script checks its
  SHA-256). Our local file is named `...-PQ2_0-MTP-dv64k.gguf` in the run records: the same main
  weights with a speculative-decoding head stored beside them, which our Part 3 runs do not use.
- **Server.** Our runs used a local build of PrismML's llama.cpp (release `prism-b10743-adfffbe`
  plus later commits; `third_party/llama-prism-patches/` records it exactly). `grade.py`
  downloads the public release `prism-b10743-adfffbe`. Stock llama.cpp cannot load this model
  format.
- **Start-up check.** Before any event the system runs one greedy call on a known window and
  compares the answer with a stored record; if it does not match, no model call is made and
  every event gets the raw lines. Our record is pinned to our build and model file, so on your
  machine `grade.py` qualifies the check once for your runtime
  (`data/canary_27b_local.json`), and only if the model answers that window correctly. It says
  so when it does.
- **Answers.** The agents sample (the server's defaults; the client sends only a seed). On
  other hardware or another build the same seed gives other text. Expect the same kind of
  outcome as in `results/RESULTS.md`, not the same words.
- **Tested on:** Windows 11, Python 3.11, RTX 5060 Ti 16 GB (about 11 GB of GPU memory in use
  with the model loaded at context 32768). The download script also lists a Linux x64 build;
  we have not run it.

## The system

```
event window ─► validate (C1) ─► transform (C2): numbered lines, clipped to a token budget
   ─► code searches the procedure library (retrieval gate; C3)
   ─► Evidence agent: cites 1 to 6 line ids                               (contract C4E)
   ─► hand-off, made by code: the trigger and exactly the cited lines      (contract HO)
   ─► Procedure agent: search_procedures / get_procedure on the tool server, then
      {"procedure", "summary"}                                             (contract C4P)
   ─► postprocess ─► gates: retrieval, bytes, coverage, grounding ─► digest (C5)
   any failure ─► the raw log lines, with a reason code
```

- **Two agents, one tool server.** The Procedure agent never sees the window, only the hand-off.
  It does not know the library; it has to look it up. The tool server (`proclib/`) is a separate
  process that speaks MCP over HTTP.
- **Reliability around the tool.** Three attempts per call with a 2 s timeout and backoff, a
  circuit breaker, and a pin of the library's content: a record whose text differs from the
  pinned one is refused (fallback `LIBRARY_ALTERED`).
- **Token budget.** The target hardware is a cluster of ARM processors, where the 27B is
  planned to generate 5 to 7 tokens per second. An event has half an hour before downlink, so
  all model calls of one event share 7000 generated tokens (1800 s at 5 tokens/s, less 2000 for
  reading prompts). Each call gets a thinking cap from what is left; at the cap the server ends
  the thinking and the model still answers, so no reply is cut off. The runs here are on a GPU
  because that is what we have; the budget is the same.
- **Fallback reasons you may see:** `GROUNDING`, `COVERAGE`, `RETRIEVAL`, `BYTES` (a gate),
  `EVIDENCE_LOW` (the Evidence agent found nothing that explains the trigger), `C4P_ROUNDS`
  (the Procedure agent used its four tool rounds without a final answer), `TOOL_UNAVAILABLE`,
  `LIBRARY_ALTERED`, `LIBRARY_VERSION`, `DEADLINE`, `C4_TRUNCATED`, `C3_CTX`.
- **Known limits of the grounding gate.** It does not read the repeat count in `[x6 over 120s]`
  or the time column of a line, so a summary that quotes either is refused.
- **Known limit of the answer schema.** It holds the summary to 160 characters. A longer summary
  is cut there, and if the cut falls inside a number the grounding gate refuses it (case N03).

## Layout

| Path | What |
|---|---|
| `digest/` | the pipeline: `validate`, `transform`, `represent`, `agents` (both agents, the hand-off, the token budget), `llm` (model calls), `toolclient` (MCP client: retry, breaker, pin), `postprocess`, `policy` (gates, fallback), `observe` (stage records), `pipeline`, `cli` |
| `proclib/` | the procedure-library MCP server (`search_procedures`, `get_procedure`) and its fault knobs |
| `data/` | the channel dictionary, the procedure library and its pin, the start-up check records, tokenizer files |
| `sim/` | the simulator: 60 development windows (`scenarios.py`), the Part 3 evaluation windows (`pa3_cases.py`), the start-up record maker (`make_canary.py`) |
| `eval/` | `evalkit.py`, the 19 locked cases from Part 2, the 4 Part 3 cases, checks, configs |
| `scripts/grade.py` | the one entry point: `run` and `show` |
| `scripts/fetch_large_files.py` | downloads and verifies the model file and the server |
| `scripts/run_agents.py`, `run_agents_suite.py` | how our runs were made: start the server, run windows, write records |
| `scripts/make_results.py`, `transcript.py`, `pa3_eval_report.py`, `collect_evaluation.py` | write `results/RESULTS.md` and the reports from the records |
| `scripts/standin_injection_counts.py` | reproduces the stand-in rows of the injection table (rules, no model) |
| `results/` | our run records and `RESULTS.md` |
| `tests/` | contract, gate, tool-client and tokenizer tests (no model) |
| `third_party/llama-prism-patches/` | the exact server build of our runs |

## The command behind each table of results/RESULTS.md

| Table | Command |
|---|---|
| Three example events | `python scripts/run_agents.py 27b --seeds 1 --windows 0 3 4 --label 27b_gate_fix_smoke --trace-thinking` |
| Fault injections, 27B | `python scripts/run_agents.py 27b --seeds 1 --windows 5 6 7 --label 27b_frozen3 --trace-thinking`, and with `--windows 4 5 6 7 --fault FI5_library --mode before` (then `after`), `--windows 0 6 --fault FI6_tool_timeout --mode before` (then `after`) |
| Fault injections, stand-in | `python scripts/standin_injection_counts.py` |
| Evaluation, 27B | `python scripts/run_agents.py 27b --exec python eval/evalkit.py run --config eval/eval_pa3_27b_new.json` (Part 3 cases) and `--config eval/eval_pa3_27b.json` (locked cases), with `DIGEST_SEED=1` |
| Evaluation, stand-in | `python eval/evalkit.py run --config eval/eval_pa3_standin_new.json` and `--config eval/eval_pa3_standin.json` |
| RESULTS.md itself | `python scripts/make_results.py` |

`scripts/run_agents.py` starts our own local server (it expects the model under `%LLM_HOME%`);
`python scripts/grade.py run --full` runs the same suite runner and evaluation against the
server it starts for you.

## History in this repository

- `PART2_README.md` is the README of Part 2 (Oct 30), whose pipeline this system is built on.
  Its hardware section describes Part 2's target at that time. The target is now a cluster of
  ARM processors.
- `NOV30_README.md` describes the first Part 3 draft (`logdigest/`, `kb/`,
  `scripts/run_all.py`, `results/bonsai2-*`), kept for reference and on branch `nov30-draft`.
  It is not part of the system above.
- Tags `design-frozen`, `design-frozen-2` and `design-frozen-3` mark the three times the design
  was frozen before runs. The results are from `design-frozen-3`; earlier runs are kept under
  `results/agents/` with names that say what they are (`*_mtp`, `*_gate_v1`).

## Use of AI tools

Developed with Claude (Anthropic): Claude wrote the code and ran the experiments under
Tyler Lindsay's direction; he reviewed the result and is responsible for it.
