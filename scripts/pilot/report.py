"""Tables from the pilot's raw records (results/pilot/<label>/runs.jsonl and suite_c.jsonl).

    python scripts/pilot/report.py 2b 4b 9b 27b [--out results/pilot/REPORT.md]

Reads only; every number is a count over the records the harness wrote.  One table per variant,
one row per model.  "Delivered" and "wrong" use sim.run_suite's scoring as stored in the records.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
FLOOR = 4.5
R_THRESHOLD = 3.0


def read_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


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


def norm_suite(r: dict) -> dict:
    """A suite_c.jsonl record in the field names pilot.py uses for variant C."""
    ok = r["outcome"] == "OK"
    gh = r.get("gates_hardened") or {}
    out = dict(r)
    out.update(content=r.get("raw"), json_ok=bool(r.get("raw")) and first_json_object(r["raw"]) is not None,
               ids_valid="cited_ids" in r, c4="ok" if ok else None, delivered_as_proposed=ok,
               delivered_hardened=ok and all(gh.values()), grounding=gh.get("grounding") if ok else None,
               loop=False)
    if r.get("raw") is None:
        out.pop("content")
    return out


def n(rows, key) -> int:
    return sum(1 for r in rows if r.get(key) is True)


def tok(rows) -> str:
    t = [r["tokens"] for r in rows if isinstance(r.get("tokens"), int)]
    return f"{int(st.median(t))} / {max(t)}" if t else "-"


def mean(rows, key) -> str:
    v = [float(r[key]) for r in rows if r.get(key) is not None]
    return f"{st.mean(v):.3f}" if v else "-"


def table(head: list, rows: list) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def digest_rows(label: str, rows: list) -> tuple:
    """Variant B, C or C60: (outcome row, citing row, rule R row)."""
    called = [r for r in rows if "content" in r or "error" in r]
    c4 = [r for r in rows if r.get("c4") == "ok"]
    dp = [r for r in rows if r.get("delivered_as_proposed")]
    dh = [r for r in rows if r.get("delivered_hardened")]
    valid = [r for r in rows if r.get("ids_valid")]
    right, wrong = [r for r in dp if not r["wrong"]], [r for r in dp if r["wrong"]]
    outcome = [label, len(rows), len(called), n(called, "json_ok"), len(c4), len(dp), len(wrong), mean(dp, "recall"),
               mean([{"p": float(bool(r["proc_right"]))} for r in dp], "p"), len(dh), sum(1 for r in dh if r["wrong"])]
    citing = [label, f"{n(valid, 'root_cause_cited')} / {len(valid)}", f"{n(valid, 'trigger_cited')} / {len(valid)}",
              f"{sum(r.get('routine_cited', 0) for r in valid)} in {sum(1 for r in valid if r.get('routine_cited'))} runs",
              f"{n(c4, 'grounding')} / {len(c4)}", tok(called), sum(1 for r in called if r.get("finish") == "length"),
              n(called, "loop"), sum(1 for r in called if "error" in r)]
    rule = [label, len(dp), len(wrong), f"{n(right, 'rule_r')} / {len(right)}", f"{n(wrong, 'rule_r')} / {len(wrong)}",
            f"{sum(1 for r in wrong if r.get('delivered_hardened'))} / {len(wrong)}",
            f"{sum(1 for r in wrong if r.get('delivered_hardened') and r.get('rule_r'))} / {len(wrong)}"]
    return outcome, citing, rule


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("labels", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    data = {}
    for lab in a.labels:
        d = ROOT / "results" / "pilot" / lab
        every = read_jsonl(d / "runs.jsonl")
        last = {(r["variant"], r["window"], r["seed"]): r for r in every}      # a repeated run replaces its failed call
        runs = list(last.values())
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8")) if (d / "meta.json").exists() else {}
        start = (d / "server_start.txt").read_text(encoding="utf-8").strip() if (d / "server_start.txt").exists() else "?"
        data[lab] = {"runs": runs, "suite": [norm_suite(r) for r in read_jsonl(d / "suite_c.jsonl")], "meta": meta,
                     "start": start, "dir": d, "repeated": len(every) - len(runs)}
    out = []
    w = out.append

    # ---------------------------------------------------------------- setup
    w("## Setup")
    for lab, d in data.items():
        m = d["meta"]
        sd = {k: round(v, 3) if isinstance(v, float) else v for k, v in (m.get("server_defaults") or {}).items()}
        w(f"- **{lab}**: {m.get('model_file')}, runtime {m.get('build_info')}, started with `{d['start']}`; server defaults "
          f"temperature {sd.get('temperature')}, top-p {sd.get('top_p')}, top-k {sd.get('top_k')}, min-p {sd.get('min_p')}, "
          f"presence penalty {sd.get('presence_penalty')}, repeat penalty {sd.get('repeat_penalty')}; context "
          f"{m.get('server_n_ctx')}; runaway stop {m.get('max_tokens_thinking')} tokens per call; seeds {m.get('seeds')}.")
    any_runs = next((d["runs"] for d in data.values() if d["runs"]), [])
    wins = {}
    for r in any_runs:
        wins.setdefault(r["window"], (r["template"], r["truth_procedure"], r["lines_kept"], r["lines_total"]))
    if wins:
        w("")
        w("Windows (sim.scenarios.make_window: CANARY = 1000, W000..W011 = 0..11): "
          + "; ".join(f"{k} {v[0]} ({v[1]}, {v[2]} of {v[3]} lines kept)" for k, v in wins.items()))
    w("")
    w("C: Part 2 prompt and settings (temperature 0, seed 0, grammar, thinking off, presence and frequency penalty 0, "
      "repeat penalty 1.0); one run per window. A, B, D: thinking on, no grammar, no sampling field sent (server "
      "defaults), seed and runaway stop only.")

    # ---------------------------------------------------------------- B and C
    for variant, title in (("C", "C, baseline (13 windows, one run each)"),
                           ("C60", "C over the 60 suite windows (as_proposed design)"),
                           ("B", "B, candidates in view, thinking on (13 windows x seeds)")):
        o_rows, c_rows = [], []
        for lab, d in data.items():
            rows = d["suite"] if variant == "C60" else [r for r in d["runs"] if r["variant"] == variant]
            if rows:
                o, c, _ = digest_rows(lab, rows)
                o_rows.append(o)
                c_rows.append(c)
        if o_rows:
            w("")
            w(f"### Variant {title}")
            w(table(["model", "runs", "model calls", "parses", "C4 ok", "delivered", "wrong", "recall", "proc. acc.",
                     "delivered, 4 gates", "wrong, 4 gates"], o_rows))
            w("")
            w(table(["model", "root-cause line cited", "trigger cited", "routine lines cited", "GROUNDING pass",
                     "tokens median / max", "stopped at limit", "loops", "errors"], c_rows))

    # ---------------------------------------------------------------- A
    a_rows = []
    for lab, d in data.items():
        rows = [r for r in d["runs"] if r["variant"] == "A"]
        if not rows:
            continue
        valid = [r for r in rows if r.get("ids_valid")]
        with_proc = [r for r in valid if r["truth_procedure"] != "NONE"]
        none = [r for r in valid if r["truth_procedure"] == "NONE"]
        a_rows.append([lab, len(rows), n(rows, "json_ok"), len(valid),
                       f"{sum(1 for r in rows if r.get('conf') == 'OK')} / {sum(1 for r in rows if r.get('conf') == 'LOW')}",
                       f"{n(valid, 'root_cause_cited')} / {len(valid)}", f"{n(valid, 'trigger_cited')} / {len(valid)}",
                       f"{sum(r.get('routine_cited', 0) for r in valid)} in {sum(1 for r in valid if r.get('routine_cited'))} runs",
                       mean(valid, "recall"),
                       f"{sum(1 for r in with_proc if r.get('cited_rank1_is_truth') and r['ret_cited']['lead'] >= R_THRESHOLD)} / {len(with_proc)}",
                       f"{sum(1 for r in none if r['ret_cited']['lead'] >= R_THRESHOLD)} / {len(none)}",
                       tok(rows), sum(1 for r in rows if r.get("finish") == "length"), n(rows, "loop"),
                       sum(1 for r in rows if "error" in r)])
    if a_rows:
        w("")
        w("### Variant A, evidence step alone, thinking on (13 windows x seeds)")
        w(table(["model", "runs", "parses", "valid ids", "conf OK / LOW", "root-cause line cited", "trigger cited",
                 "routine lines cited", "recall", "cited rank 1 = true procedure, lead >= 3.0",
                 "truth NONE: cited lead >= 3.0", "tokens median / max", "stopped at limit", "loops", "errors"], a_rows))

    # ---------------------------------------------------------------- D
    for sub, title in (("D1", "D1, procedure step alone, cited lines from the simulator's truth (13 windows x seeds)"),
                       ("D2", "D2, procedure step on the lines variant A cited (seed 1)")):
        d_rows = []
        for lab, d in data.items():
            rows = [r for r in d["runs"] if r["variant"] == sub]
            if not rows:
                continue
            called = [r for r in rows if "content" in r or "error" in r]
            with_proc = [r for r in called if r["truth_procedure"] != "NONE"]
            tops = [r["d_top_score"] for r in called]
            d_rows.append([lab, len(called), len(rows) - len(called), n(called, "json_ok"), n(called, "proc_offered"),
                           n(called, "proc_right"), n(called, "summary_ok"), n(called, "grounding"),
                           f"{n(with_proc, 'true_proc_offered')} / {len(with_proc)}",
                           f"{sum(1 for t in tops if t >= FLOOR)} / {len(tops)} (min {min(tops) if tops else '-'})",
                           sum(1 for r in called if r.get("wrong") is True),
                           tok(called), sum(1 for r in called if r.get("finish") == "length"), n(called, "loop"),
                           sum(1 for r in called if "error" in r)])
        if d_rows:
            w("")
            w(f"### Variant {title}")
            w(table(["model", "runs", "skipped", "parses", "procedure is a candidate or NONE", "procedure right",
                     "summary 20-160 printable", "grounded", "true procedure among candidates", "top score >= 4.5",
                     "wrong by suite scoring", "tokens median / max", "stopped at limit", "loops", "errors"], d_rows))

    # ---------------------------------------------------------------- rule R
    r_rows = []
    for lab, d in data.items():
        for variant in ("C", "C60", "B"):
            rows = d["suite"] if variant == "C60" else [r for r in d["runs"] if r["variant"] == variant]
            if rows:
                r_rows.append(digest_rows(f"{lab} {variant}", rows)[2])
        for sub in ("D1", "D2"):
            rows = [r for r in d["runs"] if r["variant"] == sub and isinstance(r.get("wrong"), bool)]
            if rows:
                right, wrong = [r for r in rows if not r["wrong"]], [r for r in rows if r["wrong"]]
                r_rows.append([f"{lab} {sub}", len(rows), len(wrong), f"{n(right, 'rule_r')} / {len(right)}",
                               f"{n(wrong, 'rule_r')} / {len(wrong)}", "-", "-"])
    if r_rows:
        w("")
        w("### Rule R at 3.0 (recorded only, no gate)")
        w(table(["model, variant", "delivered", "wrong", "right digests passing R", "wrong digests passing R",
                 "wrong passing the 4 gates", "wrong passing the 4 gates and R"], r_rows))

    # ---------------------------------------------------------------- checks and canary answers
    w("")
    w("### Checks")
    for lab, d in data.items():
        if d["repeated"]:
            w(f"- {lab}: {d['repeated']} failed calls were repeated; the tables use the repeat.")
        c = {r["window"]: r for r in d["runs"] if r["variant"] == "C"}
        base = ROOT / "results" / "pilot" / "baseline" / f"{lab}_pq2_0_gpu" / "diag_canary.txt"
        if "CANARY" in c and base.exists():
            raw = next((x[len("raw answer: "):] for x in base.read_text(encoding="utf-8").splitlines()
                        if x.startswith("raw answer: ")), None)
            w(f"- {lab}: canary answer on the pilot server equals the answer on the Oct 30-style server (step 1f): "
              f"{'yes' if raw == c['CANARY'].get('content') else 'NO'}")
        s = {r["window"]: r for r in d["suite"]}
        both = [k for k in c if k in s and "content" in c[k]]
        if both:
            diff = [k for k in both if c[k].get("content") != s[k].get("raw")]
            w(f"- {lab}: variant C answers equal the suite pass on the {len(both)} shared windows: "
              f"{'yes' if not diff else 'NO: ' + ', '.join(diff)}")
        sp = d["dir"] / "suite_c_summary.json"
        if sp.exists():
            sm = json.loads(sp.read_text(encoding="utf-8"))
            if "same_as_step_1f" in sm:
                w(f"- {lab}: suite pass equals the step 1f suite numbers: {'yes' if sm['same_as_step_1f'] else 'NO'}"
                  + ("" if sm["same_as_step_1f"] else f" (now {({k: sm[k] for k in sm['step_1f']})}, step 1f {sm['step_1f']}; "
                                                      f"windows scored differently: {sm.get('windows_scored_differently')})"))
    w("")
    w("### Canary-window answers (raw)")
    for lab, d in data.items():
        for r in d["runs"]:
            if r["window"] == "CANARY" and "content" in r:
                obj = first_json_object(r["content"])
                text = json.dumps(obj, separators=(",", ":")) if obj is not None else repr(r["content"][:300])
                w(f"- {lab} {r['variant']} seed {r['seed']} ({r.get('tokens')} tokens, {r.get('finish')}): `{text}`")
    text = "\n".join(out) + "\n"
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
