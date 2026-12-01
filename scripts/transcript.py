"""A readable transcript of one event from its stage records (the "trace" of a run record).

Used by scripts/grade.py and scripts/make_results.py. It prints what each agent answered, what
the code handed from the first to the second, every tool call with the records the library
returned, the gates, what goes down to the ground, and the token budget. Reads only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def window_lines(window: dict) -> dict:
    """Every numbered line of a window by id (ids are assigned before clipping, so they do not
    depend on the tokenizer)."""
    from digest.transform import build_lines
    from digest.validate import validate
    icd = json.loads((ROOT / "data" / "icd_v3.json").read_text(encoding="utf-8"))
    return {ln.id: ln for ln in build_lines(validate(window, icd, True), icd)}


def _short(text: str, n: int = 150) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n - 3] + "..."


def _budget(c: dict) -> str:
    if "think_cap" not in c:
        return f"{c.get('tokens')} tokens"
    return (f"thinking {c['thinking_tokens']} of at most {c['think_cap']} tokens"
            f"{', answer forced at the cap' if c['forced'] else ''}, answer {c['answer_tokens']} tokens")


def _tool_result(c: dict) -> list:
    if not c["ok"]:
        return [f"      -> no usable result after {c['attempt']} attempt(s)" + (f": {_short(c['result'])}" if c.get("result") else "")]
    try:
        data = json.loads(c["result"])
    except (TypeError, ValueError):
        return [f"      -> returned {', '.join(c.get('returned') or []) or 'nothing'} ({c['attempt']} attempt(s))"]
    records = data["results"] if "results" in data else [data]
    out = [f"      -> library {data.get('library')}, {c['attempt']} attempt(s), {len(records)} record(s)"]
    for r in records:
        score = f" (score {r['score']})" if "score" in r else ""
        out.append(f"         {r['id']}{score}: {r['title']}. Symptoms: {_short(r['symptoms'], 110)}")
    return out


def transcript(trace: list, window: dict | None = None, truth: str | None = None, digest: dict | None = None) -> str:
    """trace: the stage records of one event. window: the event window, to show the hand-off text."""
    stage = {r["stage"]: r for r in trace if r.get("win") not in ("STARTUP", "CANARY", "RUN")}
    out = []
    w = out.append
    first = next(iter(stage.values()), {})
    w(f"Event {first.get('win', '?')}" + (f". True procedure: {truth}." if truth else "") + f" Seed {first.get('seed')}.")
    tr = stage.get("transform", {})
    if tr:
        w(f"Window: {tr.get('lines_kept')} of {tr.get('lines_total')} numbered lines kept ({tr.get('ctx_tokens')} of "
          f"{tr.get('budget')} tokens).")
    rp = stage.get("represent", {})
    for c in rp.get("tool_calls", []):
        w(f"Code, before any model call: {c['name']}(the window's terms)")
        out.extend(_tool_result(c))
    if rp.get("bm25_top") is not None:
        w(f"   retrieval gate: top score {rp['bm25_top']} (floor 4.5)" + (f", margin {rp['bm25_margin']}" if rp.get("bm25_margin") is not None else ""))
    ev = stage.get("evidence")
    cited = None
    if ev:
        w(f"Agent 1, Evidence ({ev.get('model')}): {_budget(ev)}, finish {ev.get('finish')}, {round(ev.get('ms', 0) / 1e3, 1)} s")
        w(f"   answer: {_short(ev.get('answer', ''), 300)}")
        if ev.get("error"):
            w(f"   refused: {ev['error']}")
        try:
            cited = sorted(set(json.loads(ev["answer"])["evidence"]))
        except Exception:  # noqa: BLE001
            cited = None
    ho = stage.get("handoff")
    if ho:
        w(f"Hand-off, made by code ({ho.get('n_lines')} lines, {ho.get('bytes')} bytes): this is all Agent 2 sees of the event")
        if window is not None and cited:
            lines, trig = window_lines(window), window["trigger"]
            w(f"   FDIR {trig['fault_id']} SEV{trig['severity']} {trig['subsystem']}: {trig['msg']}")
            w("   CITED LINES (T = seconds from trigger):")
            for i in cited:
                if i in lines:
                    w("   " + lines[i].render())
    pr = stage.get("procedure")
    if pr:
        w(f"Agent 2, Procedure ({pr.get('model')}): {len(pr.get('model_calls', []))} model call(s), "
          f"{len(pr.get('tool_calls', []))} tool call(s), {round(pr.get('ms', 0) / 1e3, 1)} s")
        tools = list(pr.get("tool_calls", []))
        for k, c in enumerate(pr.get("model_calls", []), 1):
            w(f"   call {k}: {_budget(c)}, finish {c.get('finish')}")
            w(f"      says: {_short(c.get('answer', ''), 300)}")
            try:
                asked = "tool" in json.loads(c["answer"])
            except Exception:  # noqa: BLE001
                asked = False
            if asked and tools:
                out.extend(_tool_result(tools.pop(0)))
        if pr.get("error"):
            w(f"   refused: {pr['error']}")
    pol = stage.get("policy")
    if pol:
        w("Gates: " + ", ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in pol.get("gates", {}).items()))
    outp = stage.get("output", {})
    if outp.get("conf") == "OK":
        w("Sent to the ground: the digest" + (f" ({outp.get('bytes')} bytes)" if outp.get("bytes") else ""))
    elif outp:
        w(f"Sent to the ground: the raw-line fallback, reason {', '.join(outp.get('why', []))}"
          + (f" ({outp.get('bytes')} bytes)" if outp.get("bytes") else ""))
    if digest is not None:
        w("   " + json.dumps(digest, separators=(",", ":")))
    b = stage.get("budget")
    if b:
        w(f"Token budget: generated {b['generated']} of {b['pool']} tokens in {b['model_calls']} model call(s), "
          f"{b['forced_calls']} answer(s) forced at the thinking cap.")
    return "\n".join(out)


def main() -> int:
    """python scripts/transcript.py RUNS.jsonl [window index ...]: print transcripts of suite-runner records."""
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from sim.scenarios import make_window
    rows = [json.loads(x) for x in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if x.strip()]
    wanted = {int(x) for x in sys.argv[2:]}
    for r in rows:
        if wanted and r["window"] not in wanted:
            continue
        print(transcript(r["trace"], make_window(r["window"])[0], r["truth_procedure"], r["digest"]))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
