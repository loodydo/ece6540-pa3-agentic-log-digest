"""Variant C over the whole development suite, with the answers kept.

sim.run_suite scores the 60 suite windows but does not store what the model cited.  This runs
the same windows through the same pipeline (Part 1 design "as_proposed", Part 2 settings:
temperature 0, seed 0, output grammar, thinking off) and writes one JSON line per window with
the raw answer, the digest, run_suite.score() and the two retrieval results that pilot.py
records.  It changes no file: like scripts/diag_canary.py it wraps functions in this process
only (gates, represent, generate, and the request, to which it adds presence_penalty 0,
frequency_penalty 0 and repeat_penalty 1.0 so a server started with other sampling defaults
gives the same greedy answer).

    python scripts/pilot/suite_c.py --server URL --model-file GGUF --label 4b

Writes results/pilot/<label>/suite_c.jsonl and suite_c_summary.json, and prints the summary
beside the step 1f run of the same model (results/server/<label>_pq2_0_gpu/summary.json).
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot as P  # noqa: E402  (puts the repository root on sys.path)

import digest.infer as I  # noqa: E402
import digest.pipeline as PL  # noqa: E402
import sim.run_suite as RS  # noqa: E402
from sim.scenarios import make_suite  # noqa: E402


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--baseline-label", help="results/server/<this>/summary.json from step 1f (default <label>_pq2_0_gpu)")
    ap.add_argument("--limit", type=int, default=60, help="first N suite windows only (harness check; the pass is 60)")
    a = ap.parse_args()
    url = a.server.rstrip("/")
    seen: dict = {}

    real_gates, real_represent, real_post = PL.gates, PL.represent, I._post_json

    def spy_gates(draft, prompt, ctx, cfg):
        g = real_gates(draft, prompt, ctx, cfg)
        seen.update(draft=draft, gates=g, gates_hardened=real_gates(draft, prompt, ctx, PL.Config()))
        return g

    def spy_represent(*args, **kw):
        prompt = real_represent(*args, **kw)
        seen["prompt"] = prompt
        return prompt

    def spy_post(u, payload, *args, **kw):
        if u.endswith("/v1/chat/completions"):
            payload = {**payload, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repeat_penalty": 1.0}
            seen["request_fields"] = sorted(k for k in payload if k not in ("messages", "grammar"))
        return real_post(u, payload, *args, **kw)

    PL.gates, PL.represent, I._post_json = spy_gates, spy_represent, spy_post
    backend = I.ServerBackend(url, model_file=a.model_file)
    real_generate = backend.generate

    def spy_generate(prompt):
        raw = real_generate(prompt)
        seen.update(raw=raw.text, tokens=raw.n_tokens, finish=raw.finish)
        return raw

    backend.generate = spy_generate
    cfg = PL.Config.as_proposed()
    cfg.budget_tokenizer = "server"                  # as sim.run_suite does with --server
    pipe = PL.Pipeline(cfg, backend, server_url=url)

    out_dir = P.ROOT / "results" / "pilot" / a.label
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, fields = [], None
    with (out_dir / "suite_c.jsonl").open("w", encoding="utf-8") as f:
        for window, truth in make_suite(60)[:a.limit]:   # i = 0..59, the development suite
            seen.clear()
            try:
                d = pipe.run(window)
                outcome = d["conf"]
            except Exception as e:                   # as_proposed has no fail-safe
                d, outcome = {"why": [type(e).__name__], "error": str(e)[:200]}, "CRASH"
            ctx, prompt = pipe.last_ctx, seen.get("prompt")
            fields = seen.get("request_fields") or fields
            rec = {"variant": "C60", "window": window["window_id"], "seed": 0, "template": truth["template"],
                   "truth_procedure": truth["procedure"], "outcome": outcome, "why": d.get("why", []),
                   "raw": seen.get("raw"), "tokens": seen.get("tokens"), "finish": seen.get("finish"), "digest": d,
                   "lines_kept": len(ctx.lines) if ctx else None, "lines_total": len(ctx.all_lines) if ctx else None,
                   "root_cause_kept": P.root_cause_kept(ctx, truth) if ctx else None,
                   "candidates": [c[0] for c in prompt.candidates] if prompt else None,
                   "retrieval_top": prompt.retrieval_top if prompt else None,
                   "ret_window": P.retrieval(pipe.index, P.query_terms(ctx)) if ctx else None}
            obj = P.first_json_object(seen["raw"]) if seen.get("raw") else None
            ids = (obj or {}).get("evidence")
            if ctx and P.evidence_valid(ids, {ln.id for ln in ctx.lines}):
                P.cite_record(rec, ids, ctx, truth, pipe.index)
            if outcome == "OK":
                s = RS.score(d, truth, ctx, "none")
                rec.update(recall=round(s["recall"], 3), proc_right=s["proc_ok"], trigger_scored=s["trigger_cited"],
                           wrong=s["wrong"], gates=seen.get("gates"), gates_hardened=seen.get("gates_hardened"),
                           rule_r=P.rule_r(d["proc"], rec.get("ret_cited"), rec["ret_window"]))
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
            f.flush()
            rows.append(rec)
            print(json.dumps({k: rec.get(k) for k in ("window", "template", "outcome", "why", "proc_right", "wrong",
                                                       "rule_r")}), flush=True)

    ok = [r for r in rows if r["outcome"] == "OK"]
    summ = {"label": a.label, "model_file": Path(a.model_file).name, "build_info": backend.build_info,
            "design": "as_proposed", "request_fields": fields,
            "n": len(rows), "crash": sum(r["outcome"] == "CRASH" for r in rows),
            "low": sum(r["outcome"] == "LOW" for r in rows), "ok": len(ok), "ok_wrong": sum(r["wrong"] for r in ok),
            "recall_ok": round(st.mean(r["recall"] for r in ok), 3) if ok else None,
            "proc_acc_ok": round(st.mean(r["proc_right"] for r in ok), 3) if ok else None}
    base_path = P.ROOT / "results" / "server" / (a.baseline_label or f"{a.label}_pq2_0_gpu") / "summary.json"
    if base_path.exists() and len(rows) == 60:
        for s in json.loads(base_path.read_text(encoding="utf-8"))["summaries"]:
            if s["condition"] == "none__as_proposed":
                keys = ("n", "crash", "low", "ok", "ok_wrong", "recall_ok", "proc_acc_ok")
                summ["step_1f"] = {k: s[k] for k in keys}
                summ["same_as_step_1f"] = all(summ[k] == s[k] for k in keys)
                by_win = {r["win"]: r for r in s["rows"]}
                summ["windows_scored_differently"] = [
                    r["window"] for r in rows
                    if (r["outcome"], r.get("wrong")) != (by_win[r["window"]]["outcome"], by_win[r["window"]].get("wrong"))]
    (out_dir / "suite_c_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print("summary:", json.dumps(summ), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
