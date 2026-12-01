# log-digest: ECE 6930 Project Part 2 code

Goal: show that a small LLM, Bonsai 2 2B (PrismML, ternary, 0.55 GB Q2_0 GGUF on llama.cpp),
can run on the Arm cores of a space-grade AMD Versal SoC and do useful log curation. An FDIR
(fault detection, isolation and recovery) event opens a 330 s window of telemetry and
subsystem logs; the pipeline turns it into a JSON digest of about 700 bytes that cites the
evidence lines and names the matching procedure, or into a raw excerpt when any check fails.

The main defense against failure is scope: anything that goal does not need was cut, and any
failed check sends the raw lines instead. Every boundary has an executable contract
(`digest/contracts.py`, `digest/validate.py`), and four failure injections run against the
Part 1 design and the hardened one (the report discusses FI-1 and FI-4).

## Layout

```
digest/      one module per stage: validate, transform, represent (BM25 + prompt + grammar),
             infer (backends), postprocess, policy, observe; contracts.py holds C1 to C5
sim/         scenarios.py (60 synthetic windows), run_suite.py, make_canary.py, perf_model.py
emulation/   tiny Bonsai-2-format model, Q2_0 matmul harness, kernel study, reproduce.sh
data/        icd_v3.json (channel dictionary), procedures.json (corpus_v1), canary.json,
             vocab/ (llama.cpp tokenizer files and their test vectors)
tests/       tokenizer conformance (145 llama.cpp vectors) and contract and gate tests
results/     table.md, summary.json, logs/ (per-stage JSON records), kernel_study.json,
             projection.json, e2e/ (same prompt on x86, A72 and A76 builds)
```

## Quick start (about 3 minutes; no GPU, no model download, no network after install)

Tested from a clean unzip on Python 3.10, 3.11 and 3.13 with the newest numpy, tokenizers and
gguf. Run from this folder (use `python3` instead of `python` if that is what your system calls it):

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                # 10 tests, about 1 min
python -m sim.run_suite            # 60 fault windows: clean + 4 injections, Part 1 vs fixed design, about 1 min
python -m sim.perf_model           # projected time per digest on the Versal Arm cores (report Section 6)
```

`sim.run_suite` prints this table and writes it to `results/table.md`. The run is deterministic,
so you should get exactly these numbers, which are the ones in the report:

| Condition | Design | Crash | Fallback | Delivered | Delivered but wrong | Recall | Proc. acc. |
|---|---|---|---|---|---|---|---|
| none | as_proposed | 0 | 5 | 55 | 0 | 0.982 | 1 |
| none | hardened | 0 | 5 | 55 | 0 | 0.982 | 1 |
| FI1_truncation | as_proposed | 0 | 5 | 55 | 34 | 0.495 | 0.727 |
| FI1_truncation | hardened | 0 | 39 | 21 | 0 | 1.0 | 1 |
| FI2_units | as_proposed | 0 | 5 | 55 | 51 | 0.964 | 1 |
| FI2_units | hardened | 0 | 5 | 55 | 0 | 0.958 | 1 |
| FI3_tokenizer | as_proposed | 32 | 6 | 22 | 0 | 1.0 | 1 |
| FI3_tokenizer | hardened | 0 | 60 | 0 | 0 | - | - |
| FI4_runtime | as_proposed | 0 | 5 | 55 | 55 | 0.05 | 0.327 |
| FI4_runtime | hardened | 0 | 60 | 0 | 0 | - | - |
| FI4_runtime | hardened (no self-test) | 0 | 60 | 0 | 0 | - | - |

"as_proposed" is the Part 1 design and "hardened" the fixed one. "Fallback" means the window
sent raw log lines instead of a digest. `results/logs/*.jsonl` holds the per-stage records the
observability plan reads (one JSON line per stage per window).

| Injection | Boundary | How it is injected (`digest/faults.py`) |
|---|---|---|
| FI-1 silent truncation | C2 | clip mode "head": keep the oldest lines that fit |
| FI-2 unit mismatch | C1 | EPS_BATT_T reported in kelvin (+273.15) |
| FI-3 wrong tokenizer | C3 | token budget counted with the Llama-3 tokenizer |
| FI-4 runtime mismatch | C4 | pre-b11555 llama.cpp: grammar-valid noise |

The results come from a deterministic reference model (`digest/infer.py`), not Bonsai 2:
they measure the pipeline, not model quality.

## Running the real Bonsai 2

1. Use llama.cpp b11555 or newer (b11699 was used here). A shallow git clone reports
   build number 1, which the runtime check rejects; build with
   `-DLLAMA_BUILD_NUMBER=<release number>` or use a release binary.
2. Download a Bonsai 2 Q2_0 GGUF from PrismML (docs.prismml.com/download/formats).
3. Serve it with the context the contracts assume, and no output cap (the grammar bounds the
   answer and C3 reserves room for its longest form):
   `llama-server -m <bonsai-2-2b-q2_0>.gguf -c 2048 --jinja --port 8080`
4. Qualify the startup canary on that model and runtime (writes `data/canary_server.json`;
   until this passes, the hardened design keeps the LLM path off):
   `python3 -m sim.make_canary --server http://127.0.0.1:8080 --model-file <bonsai-2-2b-q2_0>.gguf`
5. Run the suite; results go to `results/server/`:
   `python3 -m sim.run_suite --server http://127.0.0.1:8080 --model-file <bonsai-2-2b-q2_0>.gguf --conditions none:as_proposed,none:hardened,FI1_truncation:hardened,FI2_units:hardened`

FI-4 needs an old llama.cpp build behind the server; the other injections are pipeline-side.

## Reproducing the hardware emulation

```
LLAMA=/path/to/llama.cpp bash emulation/reproduce.sh
```

Needs cmake, g++, the aarch64-linux-gnu cross toolchain, qemu-user-static and llvm-mca 18.
It builds llama.cpp for x86, armv8-a (Cortex-A72: Versal Gen 1 and the XQR flight parts) and
armv8.2-a with dot product (Cortex-A76, the nearest QEMU model to the VEK385's A78AE), makes a
tiny random-weight model in Bonsai 2's file format, runs the Q2_0 matmul harness on all three
ISAs, models the compiled inner loop with llvm-mca, and regenerates `results/kernel_study.json`,
`results/projection.json` and `results/e2e/`. The latency figures are projections from that
model plus AMD's clock and memory specs, not measurements on Versal hardware.

## Use of AI tools

Developed with Claude (Anthropic): Claude wrote the code and ran the experiments under
Tyler Lindsay's direction; he reviewed the result and is responsible for it.
