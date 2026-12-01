"""Run the 60-window suite: clean and each failure injection, against the Part 1 design
("as_proposed") and the hardened design. Writes per-stage logs, a summary JSON and a
markdown table under results/.

    python -m sim.run_suite                     # emulation (reference model) -> results/
    python -m sim.run_suite --server URL --model-file FILE.gguf --conditions none:hardened
                                                # real Bonsai 2 on llama-server -> results/server/
With --server the hardened design runs the LLM only after `python -m sim.make_canary --server
URL` has qualified the canary on that model and runtime; until then its self-test fails closed.
FI-4 needs an old llama.cpp build behind the server; the other faults are pipeline-side.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from collections import Counter
from pathlib import Path

from digest.faults import FAULTS
from digest.infer import GarbageBackend, ReferenceBackend, ServerBackend
from digest.observe import Observer
from digest.pipeline import Config, Pipeline
from digest.tokenizer import load_tokenizer
from sim.scenarios import make_suite

RESULTS = Path(__file__).resolve().parent.parent / "results"


def covered_items(digest: dict, ctx) -> set:
    by_id = {ln.id: ln for ln in ctx.all_lines} if ctx else {}
    items = set()
    for e in digest.get("evidence", []):
        prov = by_id[e["id"]].prov
        if prov[0] == "trigger":
            items.add(("trigger",))
        elif prov[0] == "log":
            items |= {("log", r) for r in prov[1:]}
        else:                                   # ("tlm", ch) or ("dq", ch)
            items.add((prov[0], prov[1]))
    return items


def score(digest: dict, truth: dict, ctx, fault: str) -> dict:
    quarantined = set(ctx.quarantined) if ctx else set()
    gt = {("trigger",)} | {("log", r) for r in truth["gt_log_rids"]} | \
         {("tlm", c) for c in truth["gt_channels"] if c not in quarantined}
    got = covered_items(digest, ctx)
    recall = len(gt & got) / len(gt)
    proc_ok = digest.get("proc") == truth["procedure"]
    bogus = fault == "FI2_units" and ("tlm", "EPS_BATT_T") in got
    trig = ("trigger",) in got
    return {"recall": recall, "proc_ok": proc_ok, "trigger_cited": trig, "bogus": bogus,
            "wrong": (not proc_ok) or (not trig) or recall < 0.5 or bogus}


def make_backend(kind: str, server: str | None, model_file: str | None = None):
    if server:
        return ServerBackend(server, model_file=model_file)
    return GarbageBackend() if kind == "garbage" else ReferenceBackend()


def run_condition(fault: str, mode: str, suite, server=None, selftest=None, model_file=None,
                  out: Path = RESULTS, canary: str | None = None) -> dict:
    spec = FAULTS[fault]
    base = Config.as_proposed() if mode == "as_proposed" else Config()
    cfg_kw = dict(spec.get("cfg", {}))
    if server:
        cfg_kw.setdefault("budget_tokenizer", "server")
        cfg_kw["canary"] = canary or "canary_server.json"
    if selftest is not None:
        cfg_kw["startup_selftest"] = selftest
    for k, v in cfg_kw.items():
        setattr(base, k, v)
    tag = f"{fault}__{mode}" + ("" if selftest is None else f"__selftest_{selftest}")
    out.joinpath("logs").mkdir(parents=True, exist_ok=True)
    obs = Observer(out / "logs" / f"{tag}.jsonl")
    pipe = Pipeline(base, make_backend(spec.get("backend", "reference"), server, model_file), obs,
                    server_url=server)
    wfix = spec.get("window", lambda w: w)

    rows = []
    for window, truth in suite:
        try:
            d = pipe.run(wfix(window))
            outcome = d["conf"]
        except Exception as e:                       # only possible when fail_safe is off
            d, outcome = {"why": [type(e).__name__]}, "CRASH"
            obs.emit(window["window_id"], "output", conf="CRASH", why=[type(e).__name__], error=str(e)[:200])
        row = {"win": window["window_id"], "template": truth["template"], "outcome": outcome,
               "why": d.get("why", [])}
        if outcome == "OK":
            row.update(score(d, truth, pipe.last_ctx, fault))
        rows.append(row)
    obs.close()

    ok = [r for r in rows if r["outcome"] == "OK"]
    stage = lambda s, k: [r[k] for r in obs.records if r["stage"] == s and k in r and r["win"] != "CANARY"]
    summ = {
        "condition": tag, "fault": fault, "mode": mode, "selftest": pipe.selftest, "llm_enabled": pipe.llm_ok,
        "n": len(rows), "crash": sum(r["outcome"] == "CRASH" for r in rows),
        "low": sum(r["outcome"] == "LOW" for r in rows), "ok": len(ok),
        "ok_wrong": sum(r["wrong"] for r in ok),
        "recall_ok": round(st.mean(r["recall"] for r in ok), 3) if ok else None,
        "proc_acc_ok": round(st.mean(r["proc_ok"] for r in ok), 3) if ok else None,
        "bogus_cited": sum(r.get("bogus", False) for r in ok),
        "low_reasons": dict(Counter(w for r in rows if r["outcome"] != "OK" for w in r["why"])),
        "trigger_dropped": sum(1 for x in stage("transform", "trigger_kept") if not x),
        "lines_dropped_frac": round(st.mean(a / b for a, b in zip(stage("transform", "lines_dropped"),
                                                                   stage("transform", "lines_total"))), 3),
        "prompt_tokens": stage("represent", "prompt_tokens"),
        "prompt_tokens_model": stage("represent", "prompt_tokens_model"),
        "out_tokens": stage("infer", "out_tokens"),
        "ms": {s: stage(s, "ms") for s in ("validate", "transform", "represent", "infer", "postprocess", "policy")},
        "rows": rows,
    }
    return summ


def tokenizer_gap(suite) -> dict:
    """FI-3 measurement: the same context text counted by both tokenizers."""
    from digest.transform import build_lines
    from digest.validate import validate
    icd = json.loads((RESULTS.parent / "data" / "icd_v3.json").read_text(encoding="utf-8"))
    q, l = load_tokenizer("qwen35"), load_tokenizer("llama-bpe")
    ratios = []
    for window, _ in suite:
        text = "\n".join(ln.render() for ln in build_lines(validate(window, icd, True), icd))
        ratios.append(q.count(text) / l.count(text))
    return {"qwen_over_llama_mean": round(st.mean(ratios), 3), "min": round(min(ratios), 3), "max": round(max(ratios), 3)}


def table(summaries: list) -> str:
    out = ["| Condition | Design | Crash | Fallback | Delivered | Delivered but wrong | Recall | Proc. acc. |",
           "|---|---|---|---|---|---|---|---|"]
    for s in summaries:
        out.append(f"| {s['fault']} | {s['mode']}{'' if 'selftest_' not in s['condition'] else ' (no self-test)'} "
                   f"| {s['crash']} | {s['low']} | {s['ok']} | {s['ok_wrong']} "
                   f"| {s['recall_ok'] if s['recall_ok'] is not None else '-'} "
                   f"| {s['proc_acc_ok'] if s['proc_acc_ok'] is not None else '-'} |")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", help="llama-server URL (real model); default: emulation")
    ap.add_argument("--model-file", help="GGUF served by llama-server (for its prism.* metadata)")
    ap.add_argument("--conditions", default="all", help="comma list of fault:mode, or 'all'")
    ap.add_argument("--canary", help="qualified canary file in data/ (default canary_server.json)")
    ap.add_argument("--label", help="results subfolder for a server run, e.g. 2b_q2_0 (default: server)")
    args = ap.parse_args()
    out = RESULTS / "server" / (args.label or "") if args.server else RESULTS
    suite = make_suite(60)
    if args.conditions == "all":
        conds = [(f, m, None) for f in FAULTS for m in ("as_proposed", "hardened")] + [("FI4_runtime", "hardened", False)]
    else:
        conds = [(*c.split(":"), None) for c in args.conditions.split(",")]
    summaries = [run_condition(f, m, suite, args.server, sel, args.model_file, out, args.canary)
                 for f, m, sel in conds]
    for s in summaries:
        print(f"{s['condition']:40s} crash={s['crash']:2d} low={s['low']:2d} ok={s['ok']:2d} "
              f"wrong={s['ok_wrong']:2d} recall={s['recall_ok']} proc={s['proc_acc_ok']} why={s['low_reasons']}")
    extra = {} if args.server else {"tokenizer_gap": tokenizer_gap(suite)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"summaries": summaries, **extra}, indent=1, default=str), encoding="utf-8")
    (out / "table.md").write_text(table(summaries) + "\n", encoding="utf-8")
    print(table(summaries))
    if extra:
        print(extra)
