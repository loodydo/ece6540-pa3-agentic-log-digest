"""Pilot for the Part 3 rebuild (step 2): can the models cite the line that proves the cause?

One model per invocation, against a llama-server that is already running.  The Part 2 code is
imported and used unchanged (validate, transform, represent, postprocess, policy gates, the
suite's own score function); this file only builds prompts, calls the server and records.

Windows: the canary window (sim.scenarios.make_window(1000)) and one development window per
scenario template (make_window(0) .. make_window(11)).  The held-out set (600..637) is never
generated here.

Variants
  C  baseline   the Part 2 prompt with Part 2's settings: temperature 0, seed 0, the output
                grammar, thinking off, and presence/frequency penalty 0 and repeat penalty 1.0
                so the call does not inherit the server's sampling defaults.  One run per window.
  A  evidence   the Part 2 user prompt without the CANDIDATE PROCEDURES block; the model returns
                evidence ids and conf only.  Thinking on, no grammar, server sampling defaults.
  B  in view    the Part 2 prompt exactly as it is (evidence, procedure, summary).  Thinking on,
                no grammar, server sampling defaults.
  D  procedure  the procedure step alone: trigger header, cited lines, three candidates.
                D1 = cited lines taken from the simulator's truth; D2 = the lines variant A
                cited for this model, window and seed 1.

A, B and D send no sampling field: only messages, a seed and a runaway stop (--max-tokens).

Every record also carries two retrieval results from the Part 2 index (analysis only, no gate):
  ret_window  query_terms(ctx) as Part 2 builds it: rank-1 id, top score, lead
  ret_cited   the trigger fields plus the words of the cited lines only: rank-1 id, top score, lead
lead = top score minus the second score (0 if there is no second candidate).
Rule R (threshold 3.0): a digest that names a procedure passes if that procedure is the cited
rank 1 and the cited lead is 3.0 or more; a digest that says NONE passes if the window lead is
under 3.0.

    python scripts/pilot/pilot.py --server http://127.0.0.1:8080 --model-file GGUF --label 2b \
        --variants C A B D --seeds 1 2 3 --max-tokens 8192

Appends one JSON line per run to results/pilot/<label>/runs.jsonl; a finished run is not repeated.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from digest.contracts import PRINTABLE, ContractViolation, RawOutput  # noqa: E402
from digest.infer import ServerBackend  # noqa: E402
from digest.pipeline import Config, Pipeline  # noqa: E402
from digest.policy import gates, grounded  # noqa: E402
from digest.postprocess import postprocess  # noqa: E402
from digest.represent import analyze, query_terms, represent  # noqa: E402
from digest.transform import transform  # noqa: E402
from digest.validate import validate  # noqa: E402
from sim.run_suite import score  # noqa: E402
from sim.scenarios import make_window  # noqa: E402

WINDOW_INDEXES = [1000] + list(range(12))          # canary + one per template
HELD_OUT = range(600, 638)
R_THRESHOLD = 3.0
ROUTINE = ["HK packet", "downlink queue depth", "frame CRC retry", "magnetometer saturation flag (transient)"]

SYSTEM_A = ("You curate onboard spacecraft fault logs for ground operators. Use only the numbered lines given. "
            "Return JSON with: evidence (1 to 6 line ids that best explain the event, including the FDIR trigger "
            "line) and conf (OK, or LOW if no line explains the trigger). Cite only lines that show the cause or "
            "the fault itself, never routine housekeeping. Do not recommend actions.")
SYSTEM_D = ("You match spacecraft fault evidence to a procedure for ground operators. Use only the cited lines "
            "given. Return JSON with: procedure (the candidate whose symptoms match the cited lines, or NONE if "
            "none matches) and summary (at most 160 characters: what happened and the likely cause, quoting names "
            "and values exactly as they appear in the cited lines). Do not recommend actions.")


def first_json_object(text: str):
    dec = json.JSONDecoder()
    i = text.find("{")
    while i >= 0:
        try:
            obj, _ = dec.raw_decode(text[i:])
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
        i = text.find("{", i + 1)
    return None


def loop_flag(text: str) -> bool:
    """Repeated-line loop: one line 10+ times among the last 100 lines, or a block of 2-10 lines
    repeated three times in a row at the end."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()][-100:]
    if not lines:
        return False
    counts: dict = {}
    for ln in lines:
        counts[ln] = counts.get(ln, 0) + 1
    if max(counts.values()) >= 10:
        return True
    return any(len(lines) >= 3 * k and lines[-k:] == lines[-2 * k:-k] == lines[-3 * k:-2 * k] for k in range(2, 11))


def chat(url: str, payload: dict, timeout: float = 1800.0) -> dict:
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out = json.loads(r.read())
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}", "seconds": round(time.perf_counter() - t0, 2)}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"[:300], "seconds": round(time.perf_counter() - t0, 2)}
    ch = out["choices"][0]
    msg = ch["message"]
    content, reasoning = msg.get("content") or "", msg.get("reasoning_content") or ""
    return {"content": content, "reasoning": reasoning, "finish": ch.get("finish_reason"),
            "tokens": (out.get("usage") or {}).get("completion_tokens"),
            "prompt_tokens": (out.get("usage") or {}).get("prompt_tokens"),
            "seconds": round(time.perf_counter() - t0, 2), "loop": loop_flag(reasoning + "\n" + content)}


def line_facts(ids: list, ctx, truth: dict) -> dict:
    """What the cited lines are, from the simulator's truth (never shown to the model)."""
    by_id = {ln.id: ln for ln in ctx.lines}
    cited = [by_id[i] for i in sorted(set(ids)) if i in by_id]
    gt = set(truth["gt_log_rids"])
    return {
        "trigger_cited": ctx.trigger_id in ids,
        "root_cause_cited": any(ln.prov[0] == "log" and gt & set(ln.prov[1:]) for ln in cited),
        "routine_cited": sum(any(r in ln.msg for r in ROUTINE) for ln in cited),
        "cited_text": [ln.render() for ln in cited],
    }


def root_cause_kept(ctx, truth: dict) -> bool:
    """Is a line the simulator marks as the cause among the lines the model is shown?"""
    gt = set(truth["gt_log_rids"])
    return any(ln.prov[0] == "log" and gt & set(ln.prov[1:]) for ln in ctx.lines)


def evidence_valid(ids, allowed) -> bool:
    """Contract C4's evidence rule: a list of 1 to 6 ids, each one of the lines offered."""
    return isinstance(ids, list) and 1 <= len(ids) <= 6 and all(isinstance(i, str) and i in allowed for i in ids)


def cited_terms(trig: dict, cited: list) -> set:
    """Query from the trigger fields plus the cited lines only (same rule as Part 2's query_terms:
    INFO and TRIGGER lines add no words)."""
    terms = set(analyze(f"{trig['fault_id']} {trig['subsystem']} {trig['msg']}"))
    for ln in cited:
        if ln.lvl not in ("INFO", "TRIGGER"):
            terms |= set(analyze(f"{ln.src} {ln.msg}"))
    return terms


def d_candidates(index, trig: dict, cited: list, k: int) -> list:
    return index.search(cited_terms(trig, cited), k)


def retrieval(index, terms: set) -> dict:
    """Rank-1 id, top score and lead (top minus second, second = 0 if none) from the Part 2 index."""
    hits = index.search(terms, 2)
    top = hits[0][1] if hits else 0.0
    second = hits[1][1] if len(hits) > 1 else 0.0
    return {"rank1": hits[0][0] if hits else None, "top": top, "lead": round(top - second, 3)}


def rule_r(proc, ret_cited, ret_window) -> bool:
    """Rule R at threshold 3.0 (recorded for analysis; nothing is gated on it)."""
    if proc == "NONE":
        return ret_window["lead"] < R_THRESHOLD
    return bool(ret_cited) and proc == ret_cited["rank1"] and ret_cited["lead"] >= R_THRESHOLD


def cite_record(rec: dict, ids: list, ctx, truth: dict, index) -> None:
    """Citing facts and the cited-lines retrieval result for a valid list of cited ids."""
    by_id = {ln.id: ln for ln in ctx.lines}
    cited = [by_id[i] for i in sorted(set(ids))]
    rec.update(line_facts(ids, ctx, truth))
    rec.update(cited_ids=[ln.id for ln in cited], ret_cited=retrieval(index, cited_terms(ctx.trigger, cited)))


def d_user(trig: dict, cited: list, cands: list) -> str:
    body = "\n".join(ln.render() for ln in cited)
    procs = "\n".join(f"{pid}: {title}. Symptoms: {sym}" for pid, _, title, sym in cands)
    return (f"FDIR {trig['fault_id']} SEV{trig['severity']} {trig['subsystem']}: {trig['msg']}\n"
            f"CITED LINES (T = seconds from trigger):\n{body}\n"
            f"CANDIDATE PROCEDURES:\n{procs}\nNONE: no candidate matches the cited lines.")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--variants", nargs="+", default=["C", "A", "B", "D"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--max-tokens", type=int, default=8192, help="runaway stop for the thinking variants")
    ap.add_argument("--windows", nargs="+", type=int, default=WINDOW_INDEXES)
    a = ap.parse_args()
    assert not any(i in HELD_OUT for i in a.windows), "held-out windows must not be generated"

    url = a.server.rstrip("/")
    out_dir = ROOT / "results" / "pilot" / a.label
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_path = out_dir / "runs.jsonl"
    done = set()
    if runs_path.exists():
        for line in runs_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("outcome") != "ERROR":            # a failed call is repeated by a later invocation
                done.add((r["variant"], r["window"], r["seed"]))

    backend = ServerBackend(url, model_file=a.model_file)
    cfg = Config(startup_selftest=False, budget_tokenizer="server")
    pipe = Pipeline(cfg, backend, server_url=url)
    with urllib.request.urlopen(url + "/props", timeout=10) as r:
        props = json.loads(r.read())
    dgs = (props.get("default_generation_settings") or {}).get("params") or {}
    meta = {"label": a.label, "model_file": Path(a.model_file).name, "build_info": backend.build_info,
            "server_n_ctx": (props.get("default_generation_settings") or {}).get("n_ctx"),
            "server_defaults": {k: dgs.get(k) for k in ("temperature", "top_k", "top_p", "min_p", "presence_penalty",
                                                        "frequency_penalty", "repeat_penalty", "repeat_last_n")},
            "max_tokens_thinking": a.max_tokens, "seeds": a.seeds, "windows": a.windows,
            "line_budget_tokens": cfg.n_ctx - cfg.reserve - cfg.overhead, "call_timeout_s": 1800}
    if (out_dir / "meta.json").exists():           # a later invocation adds seeds; keep the earlier ones listed
        old = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
        meta["seeds"] = sorted(set(old.get("seeds", [])) | set(a.seeds))
        meta["windows"] = list(dict.fromkeys(old.get("windows", []) + a.windows))
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("meta:", json.dumps(meta), flush=True)

    # ---- build every window once (same lines for every variant)
    built = []
    for i in a.windows:
        window, truth = make_window(i)
        if i == 1000:
            window["window_id"] = "CANARY"
        vw = validate(window, pipe.icd, cfg.c1_physical_ranges)
        ctx = transform(vw, pipe.icd, cfg, pipe.budget_tok.count)
        try:
            prompt, perr = represent(ctx, pipe.index, cfg, pipe.budget_tok.count, pipe.budget_tok.fingerprint,
                                     backend.fingerprint), None
        except ContractViolation as e:
            prompt, perr = None, e.code
        built.append((i, window["window_id"], truth, ctx, prompt, perr))

    def save(rec: dict):
        with runs_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        done.add((rec["variant"], rec["window"], rec["seed"]))
        brief = {k: rec.get(k) for k in ("variant", "window", "seed", "tokens", "finish", "json_ok", "ids_valid",
                                          "root_cause_cited", "routine_cited", "proc_right", "grounding", "rule_r",
                                          "outcome")}
        print(json.dumps(brief), flush=True)
        if rec.get("outcome") == "ERROR":          # stop at once if the server itself is gone
            try:
                with urllib.request.urlopen(url + "/health", timeout=5) as h:
                    alive = json.loads(h.read()).get("status") == "ok"
            except Exception:  # noqa: BLE001
                alive = False
            if not alive:
                print("the server no longer answers; stopping:", rec.get("error"), flush=True)
                raise SystemExit(5)

    def base(variant, wid, seed, truth, ctx, prompt):
        return {"variant": variant, "window": wid, "seed": seed, "template": truth["template"],
                "truth_procedure": truth["procedure"], "lines_kept": len(ctx.lines), "lines_total": len(ctx.all_lines),
                "ctx_tokens": ctx.ctx_tokens, "root_cause_kept": root_cause_kept(ctx, truth),
                "candidates": [c[0] for c in prompt.candidates] if prompt else None,
                "retrieval_top": prompt.retrieval_top if prompt else None,
                "ret_window": retrieval(pipe.index, query_terms(ctx))}

    def judge_digest(rec, obj, raw_text, r, truth, ctx, prompt):
        """B and C: Part 2's own C4 check, gates and suite score on the model's answer."""
        try:
            draft = postprocess(RawOutput(raw_text, r.get("tokens") or 0, "length" if r.get("finish") == "length" else "stop"),
                                prompt, ctx)
        except ContractViolation as e:
            rec.update(c4="FAIL:" + e.code, outcome="FALLBACK:" + e.code)
            return
        g = gates(draft, prompt, ctx, Config())                      # hardened gate set
        s = score(draft, truth, ctx, "none")
        rec.update(c4="ok", gates=g, grounding=g.get("grounding"), coverage=g.get("coverage"),
                   delivered_as_proposed=bool(g["retrieval"] and g["bytes"]),
                   delivered_hardened=all(g.values()), recall=round(s["recall"], 3), proc_right=s["proc_ok"],
                   wrong=s["wrong"], rule_r=rule_r(draft["proc"], rec.get("ret_cited"), rec["ret_window"]),
                   outcome="OK" if all(g.values()) else "GATED:" + ",".join(k for k, v in g.items() if not v))

    for variant in a.variants:
        # ------------------------------------------------------------------ C
        if variant == "C":
            for i, wid, truth, ctx, prompt, perr in built:
                if ("C", wid, 0) in done:
                    continue
                rec = base("C", wid, 0, truth, ctx, prompt)
                if prompt is None:
                    rec.update(outcome="FALLBACK:" + perr)
                elif prompt.retrieval_top < cfg.bm25_floor:
                    rec.update(outcome="FALLBACK:RETRIEVAL")
                else:
                    r = chat(url, {"messages": prompt.messages, "temperature": 0.0, "seed": 0, "grammar": prompt.grammar,
                                   "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": False,
                                   "presence_penalty": 0.0, "frequency_penalty": 0.0, "repeat_penalty": 1.0})
                    rec.update(r)
                    if "error" in r:
                        rec.update(outcome="ERROR")
                    else:
                        obj = first_json_object(r["content"])
                        rec.update(json_ok=obj is not None, answer=obj)
                        ids = (obj or {}).get("evidence")
                        rec.update(ids_valid=evidence_valid(ids, set(prompt.allowed_ids)))
                        if rec["ids_valid"]:
                            cite_record(rec, ids, ctx, truth, pipe.index)
                        judge_digest(rec, obj, r["content"], r, truth, ctx, prompt)
                save(rec)
        # ------------------------------------------------------------------ A and B
        if variant in ("A", "B"):
            for seed in a.seeds:
                for i, wid, truth, ctx, prompt, perr in built:
                    if (variant, wid, seed) in done:
                        continue
                    rec = base(variant, wid, seed, truth, ctx, prompt)
                    allowed = {ln.id for ln in ctx.lines}
                    if variant == "B" and prompt is None:
                        rec.update(outcome="FALLBACK:" + perr)
                        save(rec)
                        continue
                    if variant == "B" and prompt.retrieval_top < cfg.bm25_floor:
                        rec.update(outcome="FALLBACK:RETRIEVAL")
                        save(rec)
                        continue
                    if variant == "A":
                        trig = ctx.trigger
                        body = "\n".join(ln.render() for ln in ctx.lines)
                        user = (f"FDIR {trig['fault_id']} SEV{trig['severity']} {trig['subsystem']}: {trig['msg']}\n"
                                f"EVENT WINDOW (T = seconds from trigger; {ctx.n_dropped} lower-priority lines omitted):\n{body}")
                        msgs = [{"role": "system", "content": SYSTEM_A}, {"role": "user", "content": user}]
                    else:
                        msgs = prompt.messages
                    r = chat(url, {"messages": msgs, "seed": seed, "max_tokens": a.max_tokens, "cache_prompt": False})
                    rec.update(r)
                    if "error" in r:
                        rec.update(outcome="ERROR")
                        save(rec)
                        continue
                    obj = first_json_object(r["content"])
                    rec.update(json_ok=obj is not None, answer=obj)
                    ids = (obj or {}).get("evidence")
                    rec.update(ids_valid=evidence_valid(ids, allowed))
                    if rec["ids_valid"]:
                        cite_record(rec, ids, ctx, truth, pipe.index)
                        s = score({"evidence": [{"id": x} for x in sorted(set(ids))], "proc": None}, truth, ctx, "none")
                        rec.update(recall=round(s["recall"], 3))
                    if variant == "A":
                        conf = str((obj or {}).get("conf", "")).upper()
                        rec.update(conf=conf, outcome=("OK" if rec["ids_valid"] and conf == "OK" else
                                                       "LOW" if conf == "LOW" else "INVALID"))
                        if rec["ids_valid"]:       # no procedure in A: is the cited rank 1 the true procedure?
                            rec.update(cited_rank1_is_truth=rec["ret_cited"]["rank1"] == truth["procedure"])
                    else:
                        if obj is None:
                            rec.update(c4="FAIL:C4_JSON", outcome="FALLBACK:C4_JSON")
                        else:
                            judge_digest(rec, obj, json.dumps(obj, separators=(",", ":")), r, truth, ctx, prompt)
                    save(rec)
        # ------------------------------------------------------------------ D
        if variant == "D":
            a_seed1 = {}
            for line in runs_path.read_text(encoding="utf-8").splitlines() if runs_path.exists() else []:
                r0 = json.loads(line)
                if r0["variant"] == "A" and r0["seed"] == 1:
                    a_seed1[r0["window"]] = r0
            jobs = [("D1", s) for s in a.seeds] + [("D2", 1)]
            for sub, seed in jobs:
                for i, wid, truth, ctx, prompt, perr in built:
                    if (sub, wid, seed) in done:
                        continue
                    rec = base(sub, wid, seed, truth, ctx, prompt)
                    by_id = {ln.id: ln for ln in ctx.lines}
                    if sub == "D1":
                        gt_r, gt_c = set(truth["gt_log_rids"]), set(truth["gt_channels"])
                        cited = [ln for ln in ctx.lines if ln.id == ctx.trigger_id
                                 or (ln.prov[0] == "log" and gt_r & set(ln.prov[1:]))
                                 or (ln.prov[0] == "tlm" and ln.prov[1] in gt_c)]
                    else:
                        a0 = a_seed1.get(wid)
                        if not a0 or not a0.get("ids_valid") or a0.get("conf") == "LOW":
                            rec.update(outcome="SKIPPED:no usable A answer")
                            save(rec)
                            continue
                        cited = [by_id[x] for x in sorted(set(a0["answer"]["evidence"]))]
                    trig = ctx.trigger
                    cands = d_candidates(pipe.index, trig, cited, cfg.top_k)
                    rec.update(cited_ids=[ln.id for ln in cited], d_candidates=[c[0] for c in cands],
                               d_top_score=cands[0][1] if cands else 0.0,
                               ret_cited=retrieval(pipe.index, cited_terms(trig, cited)),
                               true_proc_offered=truth["procedure"] in [c[0] for c in cands] or truth["procedure"] == "NONE")
                    msgs = [{"role": "system", "content": SYSTEM_D}, {"role": "user", "content": d_user(trig, cited, cands)}]
                    r = chat(url, {"messages": msgs, "seed": seed, "max_tokens": a.max_tokens, "cache_prompt": False})
                    rec.update(r)
                    if "error" in r:
                        rec.update(outcome="ERROR")
                        save(rec)
                        continue
                    obj = first_json_object(r["content"])
                    proc, summ = (obj or {}).get("procedure"), (obj or {}).get("summary")
                    cited_text = " ".join(f"{ln.src} {ln.lvl} {ln.msg}" for ln in cited)
                    ok_sum = isinstance(summ, str) and 20 <= len(summ) <= 160 and PRINTABLE.match(summ) is not None
                    rec.update(json_ok=obj is not None, answer=obj,
                               proc_offered=proc in [c[0] for c in cands] + ["NONE"],
                               proc_right=proc == truth["procedure"], summary_ok=ok_sum,
                               grounding=bool(isinstance(summ, str) and grounded(summ, cited_text, trig)),
                               outcome="OK" if obj is not None else "INVALID")
                    if isinstance(proc, str):      # the digest these lines and this procedure would make
                        s = score({"evidence": [{"id": ln.id} for ln in cited], "proc": proc}, truth, ctx, "none")
                        rec.update(recall=round(s["recall"], 3), trigger_cited=s["trigger_cited"], wrong=s["wrong"],
                                   rule_r=rule_r(proc, rec["ret_cited"], rec["ret_window"]))
                    save(rec)
    print("done:", runs_path, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
