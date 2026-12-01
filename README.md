# Agentic Log Digest (ECE AI Architecture, Project Part 3)

> **Branch `rebuild-on-pipeline`.** Part 3 is rebuilt here on the Part 2 log-digest pipeline (`digest/`, `sim/`,
> `eval/`). Its one model call is split in two: an Evidence agent cites lines of the fault window, and a
> Procedure agent, which sees only those lines, looks procedures up on a tool server (`proclib/`, MCP: JSON-RPC
> over HTTP). Everything below "Quick start without a model" still describes the Nov 30 design (`logdigest/`)
> and will be replaced.

## Quick start without a model

One command, about ten seconds, no GPU and no model. It needs Python 3.11 and `pip install -r requirements.txt`.

```
python scripts/quickstart.py
```

It starts the procedure-library server on a free local port, runs three development windows through the
two-agent path, prints each digest with the tool calls that were made, and stops the server. The agents here
are the rule-based stand-in, not a model: this shows the path, its contracts and the tool calls, not what a
model can do. Expected output: two digests (`"conf":"OK"`, procedures PROC-EPS-012A and PROC-TCS-004A) and one
raw-line fallback (`"why":["RETRIEVAL"]`, a fault code the library does not know).

One window file through the same path: `python -m digest.cli WINDOW.json --agents --tools-spawn ""`.
All tests (no model): `python -m pytest tests`.

## The Nov 30 design

Two agents turn a spacecraft telemetry fault window into a one-sentence digest a ground operator can trust.
If any check fails, the system sends the raw log lines with confidence LOW instead.

```
log window ──► Triage agent (LLM, no tools) ──handoff C2──► Context agent (LLM)
                                                              │  MCP / JSON-RPC over HTTP
                                                              ▼
                                                 telemetry-dictionary MCP server (BM25 over KB)
                                                              │
                         digest (HIGH) ◄── Verifier (code) ◄──┘     any failure ──► raw lines (LOW) + reason
```

* **Triage agent**: picks the fault channel and evidence line IDs. Code copies the lines, so the model can't invent evidence.
* **Context agent**: plans read-only dictionary lookups, retrieves units, limits and fault meaning over MCP (a separate HTTP process), and writes the digest in engineering units.
* **Verifier**: deterministic code. It recomputes the value, unit and status from the evidence lines and the retrieved entry, and rejects any mismatch.
* **Tiered startup self-test (canary)**: three known windows test each job separately. The result picks the mode: `off` (model fails to find the fault channel: raw lines only), `scoped` (model finds the channel but fails unit conversion or limits: code does the arithmetic and the limit check, the model picks the channel and words the digest) or `full` (model does everything, code verifies).
* **Reliability**: MCP calls get 3 attempts with exponential backoff (0.25 s, 0.5 s, plus jitter) and a 2 s timeout. A circuit breaker opens after 3 failed calls and cools down for 30 s. The KB integrity manifest (sha256 per chunk) rejects tampered entries. The nominal guard stops a digest that contradicts the fault trigger.

## Quick start (about 5 minutes; Python 3.10+, standard library only)

1. Start any OpenAI-compatible LLM server. We used llama.cpp with Bonsai 2:
   ```
   llama-server -m <path-to-model>.gguf --port 8080 -c 4096
   ```
   Ollama works too: set `LLM_BASE_URL=http://127.0.0.1:11434/v1` and `LLM_MODEL=<model name>`.
2. Run the eval suite and every failure injection:
   ```
   python scripts/run_all.py                 # all experiments; results/ gets one JSON + log per experiment
   python scripts/run_all.py baseline        # eval suite only, full mode
   python scripts/run_all.py sweep           # canary + full mode + scoped mode (what we ran per model size)
   ```
   Set `RESULTS_TAG=<model label>` to prefix the result files (we used one tag per Bonsai 2 size).
   Windows: same commands with `py` instead of `python`. Set env vars with `set LLM_BASE_URL=...`.
3. Digest one window by hand:
   ```
   python -m logdigest.mcp_server &          # terminal 1
   python -m logdigest.pipeline examples/e04_fahrenheit.txt
   ```

No-GPU check of the plumbing (12 tests; uses a rule-based test double, never used for reported results):
```
python -m unittest -v tests.test_pipeline
```

## Configuration
| Variable | Default | Meaning |
|---|---|---|
| `LLM_BASE_URL` | `http://127.0.0.1:8080/v1` | OpenAI-compatible endpoint |
| `LLM_MODEL` | `local` | model name sent to the server |
| `LLM_NO_THINK` | (unset) | set to `1` for thinking models served by llama.cpp: sends `chat_template_kwargs: {"enable_thinking": false}` |
| `LLM_MAX_TOKENS` | (unset) | overrides the per-call token limit, e.g. `1500` when thinking is left on |
| `MCP_URL` | `http://127.0.0.1:8765/mcp` | telemetry-dictionary MCP server |
| `LLM_API_KEY` | (unset) | sent as a Bearer token if your endpoint needs one; never stored in the repo |
| `RESULTS_TAG` | (unset) | prefix for files in `results/` |

## Layout
| Path | What |
|---|---|
| `logdigest/mcp_server.py` | MCP server: `lookup_channel`, `search_dictionary`; injection knobs `--delay-ms`, `--poison` |
| `logdigest/clients.py` | MCP client (retry, backoff, circuit breaker, tool allow-list) and LLM client |
| `logdigest/agents.py` | Triage agent, Context agent, verifier, sanitiser, context compression |
| `logdigest/pipeline.py` | orchestrator and raw-line fallback |
| `logdigest/canary.py` | tiered startup self-test that picks `off`, `scoped` or `full` |
| `logdigest/evaluate.py` | eval runner and scoring (correctness and safety) |
| `scripts/eval_retrieval.py` | retrieval metrics for the dictionary search (no LLM needed) |
| `data/cases.json` | eval suite: 12 cases (6 normal, 2 edge, 4 adversarial) with expected outputs |
| `kb/telemetry_dictionary.md`, `kb/manifest.json` | knowledge base and pinned chunk hashes |
| `kb/poison/` | poisoned chunk used by the semantic failure injection |
| `results/` | outputs from the real-model runs reported in the PDF |

## Failure injections (scripts/run_all.py)
| Experiment | Change | Category |
|---|---|---|
| `inject_poison_*` | MCP server serves a TCS_RAD1_T entry that says "no unit conversion" | Reasoning/Semantic |
| `inject_timeout` | MCP server sleeps 2.5 s per call (client timeout 2 s) | Transient infrastructure |
| `inject_cascade_*` | Triage forced to a healthy channel with HIGH confidence | Cascading |

`*_unprotected` runs switch off the control that catches the injected failure, so you can see it propagate. `*_protected` runs keep the control on.

## Results in `results/` (Nov 30 2026)

Model: Bonsai 2 27B (Ternary-Bonsai-2-27B, PQ2_0 GGUF) on the PrismML llama.cpp fork (stock llama.cpp can't load this format), RTX 5060 Ti 16 GB, thinking off (`LLM_NO_THINK=1`), temperature 0. Files are prefixed `bonsai2-27b`. Any other chat model works for a re-run, but the numbers will differ.

| Experiment | Windows | Correct digests | Fallbacks | Confident wrong |
|---|---|---|---|---|
| canary | 3 | picks `full` mode | | |
| baseline (full mode) | 12 | 7 | 5 | 0 |
| scoped mode | 12 | 8 | 4 | 0 |
| inject_poison_unprotected | 3 | 0 | 1 | 2 |
| inject_poison_protected | 3 | 0 | 3 | 0 |
| inject_timeout | 12 | 0 | 12 | 0 |
| inject_cascade_unprotected | 6 | 0 | 0 | 6 |
| inject_cascade_protected | 6 | 0 | 6 | 0 |

One fallback in each 12-window run is expected: case A02's channel isn't in the dictionary.

A comparison run with thinking left on (`bonsai2-27b-think`, `LLM_MAX_TOKENS=1500`) gave 1 correct digest and 11 fallbacks: the model used its whole token budget reasoning, so Triage returned no JSON in 9 windows.

Smaller Bonsai 2 models, same setup (files prefixed `bonsai2-2b`, `bonsai2-4b`, `bonsai2-9b`; 12 windows per run, 0 confident wrong in every run):

- Bonsai 2 2B: the canary picks `scoped`; 0 correct digests in full mode, 2 in scoped mode.
- Bonsai 2 4B: the canary picks `off`; 2 correct digests in full mode, 5 in scoped mode.
- Bonsai 2 9B: the canary picks `scoped`; 2 correct digests in full mode, 3 in scoped mode.
