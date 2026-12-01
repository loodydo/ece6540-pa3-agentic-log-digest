"""Run development windows through the two-agent path and score them with sim.run_suite.score.

    python scripts/run_agents_suite.py --label standin --tools-spawn ""          # stand-in: NOT a model result
    python scripts/run_agents_suite.py --label 4b --server http://127.0.0.1:8081 --model-file M.gguf \
        --canary canary_4b_integrity.json --seeds 1 --tools-spawn ""
    ... --fault FI6_tool_timeout --mode before        # an injection (digest/faults.py AGENT_FAULTS)
    ... --windows 0 4 6 8 10 1000                     # a few windows instead of the 60 (1000 = canary window)

One JSON line per window and seed in results/agents/<label>/<fault>__<mode>/runs.jsonl: both
agents' raw answers, the tool calls, the digest, the score fields, and per model call its thinking
cap, thinking tokens, whether the answer was forced, answer tokens and seconds; per event the token
pool and what was generated. table.md has one row per seed and one pooled. Only sim.scenarios windows are generated; the
held-out indexes are refused.

Recorded for analysis, never gated on (computed here from data/procedures.json, not in the
pipeline): e1 = Part 2's BM25 over the cited lines whose level is not INFO or TRIGGER, ranked only
among the procedures whose fault_ids contain the trigger's fault id: the rank-1 id and its lead
over the next (a single candidate leads by its own score; no matching term gives none and 0).
e2 = the same over all kept non-INFO, non-TRIGGER lines.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from digest.faults import AGENT_FAULTS  # noqa: E402
from digest.infer import ReferenceBackend, ServerBackend  # noqa: E402
from digest.observe import Observer  # noqa: E402
from digest.pipeline import Config, Pipeline  # noqa: E402
from digest.represent import BM25, analyze  # noqa: E402
from proclib.spawn import spawn  # noqa: E402
from scripts.design_tag import design_record  # noqa: E402
from sim.run_suite import score  # noqa: E402
from sim.scenarios import make_window  # noqa: E402

HELD_OUT = range(600, 638)
PROCS = json.loads((ROOT / "data" / "procedures.json").read_text(encoding="utf-8"))["procedures"]
INDEX = BM25(PROCS)


def lead_among_fault(lines: list, fault_id: str) -> dict:
    """e1 / e2: rank 1 and its lead among the procedures that answer this fault id."""
    terms = set()
    for ln in lines:
        if ln.lvl not in ("INFO", "TRIGGER"):
            terms |= set(analyze(f"{ln.src} {ln.msg}"))
    answers = {p["id"] for p in PROCS if fault_id in p["fault_ids"]}
    hits = [h for h in INDEX.search(terms, len(PROCS)) if h[0] in answers]
    if not hits:
        return {"rank1": None, "lead": 0.0}
    return {"rank1": hits[0][0], "lead": round(hits[0][1] - (hits[1][1] if len(hits) > 1 else 0.0), 3)}


CALL_FIELDS = ("think_cap", "thinking_tokens", "forced", "answer_tokens", "tokens", "finish")


def table(rows: list, seeds: list) -> str:
    out = ["| Seed | Windows | Fallback | Delivered | Delivered but wrong | Recall | Proc. acc. "
           "| Events with a forced answer | Generated tokens per event, median / max | Fallback reasons |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for name, part in [(str(s), [r for r in rows if r["seed"] == s]) for s in seeds] + [("pooled", rows)]:
        ok = [r for r in part if r["outcome"] == "OK"]
        why = Counter(w for r in part if r["outcome"] != "OK" for w in r["why"])
        gen = [r["budget"]["generated"] for r in part if r.get("budget") and r["budget"].get("model_calls")]
        out.append(f"| {name} | {len(part)} | {len(part) - len(ok)} | {len(ok)} | {sum(r['wrong'] for r in ok)} "
                   f"| {round(st.mean(r['recall'] for r in ok), 3) if ok else '-'} "
                   f"| {round(st.mean(r['proc_ok'] for r in ok), 3) if ok else '-'} "
                   f"| {sum(1 for r in part if r.get('budget', {}).get('forced_calls'))} "
                   f"| {f'{int(st.median(gen))} / {max(gen)}' if gen else '-'} "
                   f"| {', '.join(f'{k} {v}' for k, v in sorted(why.items())) or '-'} |")
    return "\n".join(out)


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--label", required=True, help="results/agents/<label>")
    ap.add_argument("--server", help="llama-server URL; without it the agents are the rule-based stand-in")
    ap.add_argument("--model-file", help="GGUF the server loaded")
    ap.add_argument("--canary", help="canary record in data/ (with --server: an integrity record for this model)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[1])
    ap.add_argument("--windows", nargs="+", type=int, default=list(range(60)), help="sim.scenarios indexes")
    ap.add_argument("--tools-url", help="a running procedure-library server")
    ap.add_argument("--tools-spawn", metavar="FLAGS", help='start one for this run ("" for no extra flags)')
    ap.add_argument("--fault", choices=sorted(AGENT_FAULTS), default="none")
    ap.add_argument("--mode", choices=("before", "after"), default="after")
    ap.add_argument("--n-ctx-agents", type=int, default=16384)
    ap.add_argument("--event-token-pool", type=int, help="generated tokens per event (default 7000)")
    ap.add_argument("--procedure-reserve", type=int, help="tokens kept for the Procedure agent (default 2500)")
    ap.add_argument("--answer-reserve", type=int, help="tokens kept for each call's answer (default 200)")
    ap.add_argument("--deadline-s", type=float, default=1800.0)
    ap.add_argument("--trace-thinking", action="store_true", help="keep both agents' thinking text in the records")
    ap.add_argument("--out", type=Path, help="output folder (default results/agents/<label>/<fault>__<mode>)")
    a = ap.parse_args(argv)
    if any(i in HELD_OUT for i in a.windows):
        ap.error("the held-out windows (600..637) are not generated here")

    fault = AGENT_FAULTS[a.fault]
    tools = None
    if a.tools_url is None:
        tools = spawn(" ".join(x for x in (fault["tools"], a.tools_spawn or "") if x))
    tools_url = a.tools_url or tools.url
    out_dir = a.out or ROOT / "results" / "agents" / a.label / f"{a.fault}__{a.mode}"
    out_dir.mkdir(parents=True, exist_ok=True)
    stand_in = not a.server
    design = design_record()                # the frozen design this code is, written into every record
    print(f"design {design}", flush=True)
    rows = []
    try:
        with (out_dir / "runs.jsonl").open("w", encoding="utf-8") as out:
            for seed in a.seeds:
                budget = {k: v for k, v in (("event_token_pool", a.event_token_pool),
                                            ("procedure_reserve", a.procedure_reserve),
                                            ("answer_reserve", a.answer_reserve)) if v is not None}
                cfg = Config(agents=True, seed=seed, tools_url=tools_url, n_ctx_agents=a.n_ctx_agents,
                             deadline_s=a.deadline_s, trace_thinking=a.trace_thinking, **budget, **fault[a.mode])
                if a.server:
                    backend = ServerBackend(a.server, model_file=a.model_file)
                    cfg.budget_tokenizer, cfg.canary = "server", a.canary or "canary_server_integrity.json"
                else:
                    backend = ReferenceBackend()
                    if a.canary:
                        cfg.canary = a.canary
                obs = Observer()
                pipe = Pipeline(cfg, backend, obs, server_url=a.server)
                print(f"seed {seed}: model {pipe.model.name}; self-test {pipe.selftest}; LLM enabled {pipe.llm_ok}; "
                      f"tools {tools_url}{' (' + tools.banner + ')' if tools else ''}", flush=True)
                for i in a.windows:
                    window, truth = make_window(i)
                    n0, t0 = len(obs.records), time.perf_counter()
                    d = pipe.run(window)
                    seconds = round(time.perf_counter() - t0, 2)
                    rec = {r["stage"]: r for r in obs.records[n0:]}
                    ctx, ev, pr = pipe.last_ctx, rec.get("evidence", {}), rec.get("procedure", {})
                    try:
                        cited = json.loads(ev["answer"])["evidence"]
                        by_id = {ln.id: ln for ln in ctx.lines}
                        cited_lines = [by_id[x] for x in sorted(set(cited))]
                    except Exception:  # noqa: BLE001  (no usable evidence answer)
                        cited, cited_lines = None, None
                    fault_id = window["trigger"]["fault_id"]
                    row = {"label": a.label, "stand_in": stand_in, "server_command": os.environ.get("DIGEST_SERVER_COMMAND"),
                           "design": design, "fault": a.fault, "mode": a.mode, "seed": seed,
                           "window": i, "win": window["window_id"], "template": truth["template"],
                           "truth_procedure": truth["procedure"], "outcome": d["conf"], "why": d.get("why", []),
                           "proc": d.get("proc"), "summary": d.get("summary"), "cited_ids": cited,
                           "evidence_answer": ev.get("answer"), "procedure_answer": pr.get("answer"),
                           "tool_calls": rec.get("represent", {}).get("tool_calls", []) + pr.get("tool_calls", []),
                           "rounds": pr.get("rounds"),
                           "model_calls": ([{"agent": "evidence", "seconds": round(ev.get("ms", 0) / 1e3, 2),
                                             **{k: ev.get(k) for k in CALL_FIELDS}}] if "tokens" in ev else [])
                           + [{"agent": "procedure", "seconds": round(c["ms"] / 1e3, 2), "answer": c["answer"],
                               **{k: c.get(k) for k in CALL_FIELDS}} for c in pr.get("model_calls", [])],
                           "budget": {k: v for k, v in rec.get("budget", {}).items() if k not in ("win", "stage", "seed")},
                           "tokens": {"evidence": ev.get("tokens"), "procedure": pr.get("tokens")},
                           "finish": {"evidence": ev.get("finish"), "procedure": pr.get("finish")},
                           "seconds": {"event": seconds, "evidence": round(ev.get("ms", 0) / 1e3, 2),
                                       "procedure": round(pr.get("ms", 0) / 1e3, 2)},
                           "errors": {s: r["error"] for s, r in rec.items() if "error" in r},
                           "gates": rec.get("policy", {}).get("gates"),
                           "e1": lead_among_fault(cited_lines, fault_id) if cited_lines is not None else None,
                           "e2": lead_among_fault(ctx.lines, fault_id) if ctx else None,
                           "digest": d, "trace": obs.records[n0:]}
                    if a.trace_thinking:
                        row["thinking"] = {"evidence": ev.get("thinking"), "procedure": pr.get("thinking")}
                    if d["conf"] == "OK":
                        row.update(score(d, truth, ctx, "none"))
                    out.write(json.dumps(row, separators=(",", ":")) + "\n")
                    out.flush()
                    rows.append(row)
                    print(json.dumps({k: row.get(k) for k in ("seed", "win", "template", "outcome", "why", "proc",
                                                             "truth_procedure", "cited_ids", "wrong", "tokens",
                                                             "seconds")}), flush=True)
    finally:
        if tools:
            tools.stop()
    b = next((r["budget"] for r in rows if r.get("budget")), {})
    same = {True: ", pipeline code equal to the tag", False: ", PIPELINE CODE DIFFERS FROM THE TAG", None: ""}
    head = (f"{'STAND-IN (rule-based, not a model). ' if stand_in else ''}Agent mode, label {a.label}, "
            f"fault {a.fault} ({a.mode}), windows {len(a.windows)}, seeds {a.seeds}. "
            f"Design {design['tag']} (commit {design['commit']}{same[design['pipeline_equals_tag']]}). "
            f"Token budget per event: pool "
            f"{b.get('pool')}, answer reserve {b.get('answer_reserve')} per call, procedure reserve "
            f"{b.get('procedure_reserve')} ({b.get('deadline_s')} s at {b.get('gen_tokens_per_s')} tokens/s less "
            f"{b.get('prompt_reserve_tokens')}).")
    text = head + "\n\n" + table(rows, a.seeds) + "\n"
    (out_dir / "table.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
