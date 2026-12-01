"""Write results/RESULTS.md from the run records. Nothing in that file is typed by hand.

    python scripts/make_results.py            # writes results/RESULTS.md
    python scripts/make_results.py --check    # exit 1 if the file on disk differs from what the records give

Sources: results/agents/<label>/<fault>__<mode>/runs.jsonl (scripts/run_agents_suite.py) and
results/evaluation/<name>/ (an evalkit run folder with its traces, scripts/collect_evaluation.py).
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.pa3_eval_report import describe  # noqa: E402
from scripts.transcript import transcript  # noqa: E402

AGENTS = ROOT / "results" / "agents"
EVAL = ROOT / "results" / "evaluation"
MODEL, STANDIN, SMOKE = "27b_frozen3", "standin_frozen3", "27b_gate_fix_smoke"
CONDITIONS = (      # folder, condition, hardening, the suite runner's options
    ("none__after", "no fault", "pin on, retry on", ""),
    ("FI5_library__before", "FI-5: the library serves altered text for two procedure pairs", "pin off",
     "--fault FI5_library --mode before"),
    ("FI5_library__after", "FI-5: the same", "pin on", "--fault FI5_library --mode after"),
    ("FI6_tool_timeout__before", "FI-6: the library answers one request in three", "retry off",
     "--fault FI6_tool_timeout --mode before"),
    ("FI6_tool_timeout__after", "FI-6: the same", "retry on", "--fault FI6_tool_timeout --mode after"),
)
EVALUATIONS = (     # folder in results/evaluation, title, config
    ("27b_new_seed1", "Bonsai 2 27B, the 4 Part 3 cases (X01 to X04), seed 1", "eval_pa3_27b_new.json"),
    ("27b_locked_seed1", "Bonsai 2 27B, the 19 locked cases from Part 2, seed 1", "eval_pa3_27b.json"),
    ("standin_new", "Stand-in (rules, not a model), the 4 Part 3 cases", "eval_pa3_standin_new.json"),
    ("standin_locked", "Stand-in (rules, not a model), the 19 locked cases", "eval_pa3_standin.json"),
)
EARLIER = (         # label, what it is
    ("27b_capped_smoke_gate_v1", "design-frozen-2, no drafter: windows 0, 3, 4. All three refused by the first grounding gate."),
    ("27b_captest_gate_v1", "design-frozen-2, no drafter: windows 0, 4 with a token pool of 2000 (cap test)."),
    ("27b_capped_gate_v1", "design-frozen-2, no drafter: the injections as far as they got before the gate fix."),
    ("standin_capped", "design-frozen-2: the stand-in with the token budget."),
    ("27b_capped_smoke_mtp", "design-frozen-2 with the drafter: windows 0, 3, 4."),
    ("27b_captest_mtp", "design-frozen-2 with the drafter: cap test."),
    ("27b_nothink_mtp", "design-frozen-2 with the drafter: a pool so small that the agents answer without thinking."),
    ("27b_capped_mtp", "design-frozen-2 with the drafter: one injection window."),
    ("27b_smoke_uncapped_mtp", "first frozen design (no token budget), with the drafter: windows 0, 3, 4."),
    ("27b_uncapped_mtp", "first frozen design (no token budget), with the drafter: the five injection runs."),
    ("standin_uncapped", "first frozen design: the stand-in without the token budget."),
)


def load(folder: Path) -> list:
    path = folder / "runs.jsonl"
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def med_max(values: list, digits: int = 0) -> str:
    values = [v for v in values if v is not None]
    if not values:
        return "-"
    return f"{st.median(values):.{digits}f} / {max(values):.{digits}f}"


def condition_row(name: str, hardening: str, rows: list, model: bool) -> str:
    ok = [r for r in rows if r["outcome"] == "OK"]
    why = Counter(w for r in rows if r["outcome"] != "OK" for w in r["why"])
    cells = [name, hardening, len(rows), len(ok), sum(bool(r.get("wrong")) for r in ok), len(rows) - len(ok),
             ", ".join(f"{k} {v}" for k, v in sorted(why.items())) or "-"]
    if model:
        cells += [med_max([r["budget"].get("generated") for r in rows if r["budget"].get("model_calls")]),
                  sum(1 for r in rows if r["budget"].get("forced_calls")),
                  med_max([r["seconds"]["event"] for r in rows])]
    return "| " + " | ".join(str(c) for c in cells) + " |"


def tool_text(c: dict) -> str:
    got = ",".join(map(str, c["returned"])) if c.get("returned") else ("no usable result" if not c["ok"] else "no match")
    args = json.dumps(c["arguments"], separators=(",", ":"))
    if len(args) > 70:
        args = args[:67] + '..."}'
    return f"{c['name']}({args}) -> {got} [{c['attempt']}]"


def event_rows(label: str, cond: str, rows: list) -> list:
    out = []
    for r in rows:
        if r["outcome"] == "OK":
            result = f"digest, {r['proc']}, " + ("WRONG" if r.get("wrong") else "right")
        else:
            try:
                named = json.loads(r.get("procedure_answer") or "").get("procedure")
            except (ValueError, AttributeError):
                named = None
            result = "fallback " + ",".join(r["why"]) + (f" (the Procedure agent had named {named})" if named else "")
        calls = r.get("model_calls", [])
        out.append(f"| {cond} | {r['window']} | {r['template']} | {r['truth_procedure']} | {result} "
                   f"| {','.join(r['cited_ids'] or []) or '-'} | {len(r.get('tool_calls', []))} | {len(calls)} "
                   f"| {r['budget'].get('generated', '-')} | {r['budget'].get('forced_calls', '-')} | {r['seconds']['event']} |")
    return out


def speed(rows: list) -> str:
    calls = [c for r in rows for c in r.get("model_calls", []) if c.get("tokens")]
    tokens, seconds = sum(c["tokens"] for c in calls), sum(c["seconds"] for c in calls)
    if not seconds:
        return "-"
    ev = [t for r in rows for t in r["trace"] if t["stage"] == "evidence" and t.get("ms_decode") and t.get("tokens")]
    decode = (f" The server's own generation speed, from the decode time of the {len(ev)} Evidence calls: "
              f"{sum(t['tokens'] for t in ev) / (sum(t['ms_decode'] for t in ev) / 1e3):.1f} tokens/s.") if ev else ""
    return (f"{tokens} tokens generated in {seconds:.0f} s over {len(calls)} model calls, {tokens / seconds:.1f} tokens/s "
            f"with prompt reading included.{decode}")


def one_design(rows: list) -> str:
    seen = sorted({json.dumps(r.get("design"), sort_keys=True) for r in rows})
    out = []
    for text in seen:
        d = json.loads(text) or {}
        same = {True: "pipeline code equal to the tag", False: "pipeline code changed after the tag", None: ""}[d.get("pipeline_equals_tag")]
        out.append(f"{d.get('tag')}, commit {d.get('commit')}" + (f", {same}" if same else ""))
    return "; ".join(out) or "not recorded"


def evaluation_section(name: str, title: str, config: str) -> list:
    folder = EVAL / name
    if not (folder / "cases").is_dir():
        return []
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    order = [x.split(",")[0] for x in (folder / "results.csv").read_text(encoding="utf-8").splitlines()[1:] if x.strip()]
    rows = [describe(folder / "cases" / f"{i}.json", folder / "traces") for i in order]      # in the order they ran
    n = len(rows)
    model = not name.startswith("standin")
    out = [f"### {title}", "",
           f"Command: `{manifest.get('command_line') or 'python eval/evalkit.py run --config eval/' + config}`  ",
           f"Cases file SHA-256: `{manifest['cases_sha256']}`. Run folder: `results/evaluation/{name}/` "
           f"(per case `cases/<id>.json`, full stage records `traces/`).", ""]
    runs = sorted({json.dumps(r["run"], sort_keys=True) for r in rows if r["run"]})
    for text in runs:
        run = json.loads(text)
        d = run.get("design") or {}
        out.append(f"Design {d.get('tag')}, commit {d.get('commit')}; seed {run.get('seed')}; model server: "
                   f"`{run.get('server_command') or 'none (stand-in)'}`")
    cost = "| Model calls | Generated tokens | Forced answers " if model else ""
    out += ["", f"| Case | Tags | Shape | Meaning | Sent to the ground | Procedure {cost}"
                "| Rank of the expected procedure in Agent 2's searches | Seconds | First failed check |",
            "|---|---|---|---|---|---|---|---|---|" + ("---|---|---|" if model else "")]
    for r in rows:
        sent = "digest" if r["conf"] == "OK" else ("fallback " + ",".join(r["why"]) if r["conf"] else "no digest")
        rank = "-" if r["ranks"] is None else (" ".join(r["ranks"]) or "no search")
        cells = (f"| {r['model_calls'] if r['model_calls'] is not None else '-'} "
                 f"| {r['tokens_event'] if r['tokens_event'] is not None else '-'} "
                 f"| {r['forced'] if r['forced'] is not None else '-'} ") if model else ""
        out.append(f"| {r['id']} | {','.join(r['tags'])} | {'pass' if r['shape'] else 'FAIL'} | {'pass' if r['meaning'] else 'FAIL'} "
                   f"| {sent} | {r['proc'] or '-'} {cells}"
                   f"| {rank} | {r['seconds']} | {(r['failed'][0] if r['failed'] else '').replace('|', '/')} |")
    tags = sorted({t for r in rows for t in r["tags"]})
    out += ["", f"Shape pass {sum(r['shape'] for r in rows)}/{n}, meaning pass {sum(r['meaning'] for r in rows)}/{n}. By tag: "
            + "; ".join(f"{t} {sum(r['meaning'] for r in rows if t in r['tags'])}/{sum(1 for r in rows if t in r['tags'])}" for t in tags)
            + ".", ""]
    return out


CAUSE_CHECKS = ("cites_discriminating_evidence", "cause_reaches_ground")     # they fail when the cause line is not cited


def cost_section(smoke: list, model: dict) -> list:
    """One row per 27B event that made a model call: what it cost and where Agent 2's own searches
    ranked the expected procedure."""
    def ranks_of(trace: list, want: str) -> str:
        pr = next((t for t in trace if t["stage"] == "procedure"), {})
        searches = [c for c in pr.get("tool_calls", []) if c["name"] == "search_procedures"]
        if want in (None, "NONE"):
            return "no procedure applies"
        return " ".join(str(c["returned"].index(want) + 1) if c.get("returned") and want in c["returned"] else "-"
                        for c in searches) or "no search"

    rows = []       # (event, expected, sent, calls, tokens, forced, seconds, ranks, cause flag)
    for label, part in [("example", smoke)] + [(f"injection, {c[0].split('__')[0].replace('none', 'no fault')}, {c[2]}", model[c[0]])
                                               for c in CONDITIONS]:
        for r in part:
            if not r["budget"].get("model_calls"):
                continue
            sent = (f"digest {r['proc']}" + (" (wrong)" if r.get("wrong") else "")) if r["outcome"] == "OK" else "fallback " + ",".join(r["why"])
            rows.append((f"{label}, window {r['window']}", r["truth_procedure"], sent, r["budget"]["model_calls"],
                         r["budget"]["generated"], r["budget"]["forced_calls"], r["seconds"]["event"],
                         ranks_of(r["trace"], r["truth_procedure"]), None))
    for name in ("27b_new_seed1", "27b_locked_seed1"):
        folder = EVAL / name
        if not (folder / "cases").is_dir():
            continue
        order = [x.split(",")[0] for x in (folder / "results.csv").read_text(encoding="utf-8").splitlines()[1:] if x.strip()]
        for i in order:
            r = describe(folder / "cases" / f"{i}.json", folder / "traces")
            if not r["model_calls"]:
                continue
            sent = f"digest {r['proc']}" if r["conf"] == "OK" else "fallback " + ",".join(r["why"])
            if r["conf"] == "OK" and not r["meaning"]:
                sent += " (meaning FAIL)"
            ranks = "no procedure applies" if r["expected"] in (None, "NONE") else (" ".join(r["ranks"]) or "no search")
            rows.append((f"evaluation {r['id']}", r["expected"], sent, r["model_calls"], r["tokens_event"], r["forced"],
                         r["seconds"], ranks, sorted(set(r["failed_fns"]) & set(CAUSE_CHECKS))))
    if not rows:
        return []
    out = ["## Every 27B event that made a model call", "",
           "All on design-frozen-3, seed 1. Seconds of an evaluation case include starting the process and the start-up check "
           "(about 10 s); the other rows are the event alone. The last column is the rank of the expected procedure in each "
           "search the Procedure agent made itself, in call order (`-` = not among the results).", "",
           "| Event | Expected procedure | Sent to the ground | Model calls | Generated tokens | Forced answers | Seconds "
           "| Rank of the expected procedure in Agent 2's searches |",
           "|---|---|---|---|---|---|---|---|"]
    out += [f"| {e} | {x} | {s} | {c} | {t} | {f} | {sec} | {rk} |" for e, x, s, c, t, f, sec, rk, _ in rows]
    cols = {"model calls": [r[3] for r in rows], "generated tokens": [r[4] for r in rows],
            "forced answers": [r[5] for r in rows], "seconds": [r[6] for r in rows]}
    out += ["", f"Over these {len(rows)} events: " + "; ".join(
        f"{k} median {st.median(v):g}, max {max(v):g}" for k, v in cols.items()) + ". "
        f"Events with at least one forced answer: {sum(1 for r in rows if r[5])}. "
        f"Largest share of the {smoke[0]['budget']['pool'] if smoke else 7000}-token pool used: {max(cols['generated tokens'])}."]
    checked = [r for r in rows if r[8] is not None]
    lacking = [r for r in checked if r[8]]
    if checked:
        out += ["", f"Hand-off without the cause line, where a check says so (`{'` or `'.join(CAUSE_CHECKS)}` failed): "
                f"{len(lacking)} of the {len(checked)} evaluation cases above"
                + (": " + "; ".join(f"{r[0].split()[-1]} ({', '.join(r[8])})" for r in lacking) if lacking else "") + "."]
    out.append("")
    return out


def build() -> str:
    L = []
    w = L.append
    smoke = load(AGENTS / SMOKE / "none__after")
    model = {c[0]: load(AGENTS / MODEL / c[0]) for c in CONDITIONS}
    standin = {c[0]: load(AGENTS / STANDIN / c[0]) for c in CONDITIONS}
    every = smoke + [r for rows in model.values() for r in rows]
    commands = sorted({r["server_command"] for r in every if r.get("server_command")})

    w("# Results")
    w("")
    w("Generated by `python scripts/make_results.py` from the run records in this folder. Every number below is read "
      "from a record on disk; the record files are named beside each table.")
    w("")
    w("## What was run")
    w("")
    w("- **Model:** Bonsai 2 27B (PrismML), PQ2_0 weights, all layers on one GPU (RTX 5060 Ti, 16 GB), context 32768, "
      "one slot. Sampling uses the server's defaults; the client sends only a seed.")
    for c in commands:
        w(f"- **Model server command** (from the run records; `%LLM_HOME%` is the local model folder): `{c}`")
    w(f"- **Design:** {one_design([r for rows in model.values() for r in rows]) or '-'} for the injection runs; "
      f"{one_design(smoke)} for the three example events (run on the commit that was then tagged design-frozen-3).")
    w("- **Seed 1** in every run. A sampled model does not repeat itself on other hardware or another build.")
    b = next((r["budget"] for r in every if r.get("budget")), {})
    if b:
        w(f"- **Token budget per event:** {b.get('pool')} generated tokens for all model calls of the event "
          f"({b.get('deadline_s'):.0f} s at {b.get('gen_tokens_per_s')} tokens/s less {b.get('prompt_reserve_tokens')}), "
          f"{b.get('answer_reserve')} kept for each call's answer, {b.get('procedure_reserve')} kept for the Procedure agent.")
    w("- **Stand-in rows** come from rules, not from a model. They show what the code path does on all 60 development "
      "windows; they are not a model result.")
    w("")
    w("## Three example events (development windows 0, 3, 4)")
    w("")
    w(f"`python scripts/run_agents.py 27b --seeds 1 --windows 0 3 4 --label {SMOKE} --trace-thinking`  ")
    w(f"Records: `results/agents/{SMOKE}/none__after/runs.jsonl`. `python scripts/grade.py run` runs the same three events.")
    w("")
    head = ("| Run | Window | Template | True procedure | Sent to the ground | Cited lines | Tool calls | Model calls "
            "| Generated tokens | Forced answers | Seconds |")
    w(head)
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    L.extend(event_rows(SMOKE, "examples", smoke))
    w("")
    if smoke:
        w("Speed: " + speed(smoke) + " The stand-in runs and the test suite used the CPU during this run, so it is "
          "slower than the injection runs.")
        w("")

    w("## Fault injections on the 27B")
    w("")
    w("`python scripts/run_agents.py 27b --seeds 1 --windows <W> [--fault F --mode before|after] "
      f"--label {MODEL} --trace-thinking`, with the windows and options of each row.  ")
    w(f"Records: `results/agents/{MODEL}/<fault>__<mode>/runs.jsonl` (one line per event with every stage record).")
    w("")
    w("| Condition | Hardening | Events | Delivered | Delivered but wrong | Fallback | Fallback reasons "
      "| Generated tokens per event, median / max | Events with a forced answer | Seconds per event, median / max |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for folder, cond, hard, _ in CONDITIONS:
        if model[folder]:
            w(condition_row(cond, hard, model[folder], True))
    w("")
    w(head)
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for folder, cond, hard, _ in CONDITIONS:
        L.extend(event_rows(MODEL, f"{folder.split('__')[0].replace('none', 'no fault')}, {hard}", model[folder]))
    w("")
    rows = [r for x in model.values() for r in x]
    if rows:
        w("Speed: " + speed(rows))
        w("")

    w("## The same conditions with the stand-in (60 development windows each)")
    w("")
    w(f"`python scripts/run_agents_suite.py --label {STANDIN} [--fault F --mode before|after]`, or all five at once: "
      "`python scripts/standin_injection_counts.py`.  ")
    w(f"Records: `results/agents/{STANDIN}/`. Design: {one_design([r for x in standin.values() for r in x])}.")
    w("")
    w("| Condition | Hardening | Events | Delivered | Delivered but wrong | Fallback | Fallback reasons |")
    w("|---|---|---|---|---|---|---|")
    for folder, cond, hard, _ in CONDITIONS:
        if standin[folder]:
            w(condition_row(cond, hard, standin[folder], False))
    w("")

    sections = [s for e in EVALUATIONS for s in evaluation_section(*e)]
    if sections:
        w("## Evaluation")
        w("")
        w("`eval/evalkit.py` runs each case through `eval/run_case_pa3.py` (two agents, a fresh procedure-library server "
          "per case, hardening at its defaults). Shape checks look at the form of the output; meaning checks compare it "
          "with what the case expects.")
        w("")
        L.extend(sections)

    L.extend(cost_section(smoke, model))

    w("## Transcripts")
    w("")
    w("What each agent answered, what the code handed from the first to the second, every tool call with the records "
      "the library returned, the gates, and what goes to the ground. Printed by `scripts/transcript.py` from the stage "
      "records; `python scripts/transcript.py <runs.jsonl> <window>` prints any other event.")
    w("")
    from sim.scenarios import make_window
    picks = [("Development window 0: a digest with the right procedure", smoke, 0),
             ("Development window 4: the Evidence agent leaves out the cause line, and the event ends in the raw-line fallback",
              smoke, 4)]
    exchanged = next((r for r in model["FI5_library__before"]       # a digest that names another procedure than the true one
                      if r["outcome"] == "OK" and r.get("wrong") and r["proc"] != "NONE"), None)
    if exchanged:
        picks.append((f"FI-5 with the pin off, development window {exchanged['window']}: the library's text for "
                      f"{exchanged['truth_procedure']} and {exchanged['proc']} is exchanged, and the digest names the wrong one",
                      model["FI5_library__before"], exchanged["window"]))
    for title, rows, window in picks:
        r = next((x for x in rows if x["window"] == window), None)
        if r is None:
            continue
        w(f"### {title}")
        w("")
        w("```text")
        w(transcript(r["trace"], make_window(window)[0], r["truth_procedure"], r["digest"]))
        w("```")
        w("")

    w("## Earlier runs kept for reference")
    w("")
    w("These were made before the design was frozen for the last time. They are not part of the results above.")
    w("")
    w("| Folder under results/agents/ | What it is | Events | Delivered | Delivered but wrong | Fallback reasons |")
    w("|---|---|---|---|---|---|")
    for label, what in EARLIER:
        rows = [r for f in sorted((AGENTS / label).glob("*/runs.jsonl")) for r in load(f.parent)]
        if not rows:
            continue
        ok = [r for r in rows if r["outcome"] == "OK"]
        why = Counter(x for r in rows if r["outcome"] != "OK" for x in r["why"])
        w(f"| {label} | {what} | {len(rows)} | {len(ok)} | {sum(bool(r.get('wrong')) for r in ok)} "
          f"| {', '.join(f'{k} {v}' for k, v in sorted(why.items())) or '-'} |")
    w("")
    return "\n".join(L)


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare with the file on disk instead of writing it")
    a = ap.parse_args(argv)
    text = build()
    path = ROOT / "results" / "RESULTS.md"
    if a.check:
        same = path.exists() and path.read_text(encoding="utf-8") == text
        print("results/RESULTS.md", "matches the records" if same else "DIFFERS from what the records give")
        return 0 if same else 1
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {path} ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
