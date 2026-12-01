"""Probe T: does the model make a native tool call (search_procedures) and use the result?

Canary window, the lines the simulator's truth marks as cited lines, thinking on, server sampling
defaults.  First call offers one tool; the reply is checked for message.tool_calls.  Then the
tool result (three candidates) is appended and the model is asked for the final JSON.
Report only: nothing is built on it.

    python scripts/pilot/probe_tools.py --server URL --model-file GGUF --label 4b --seeds 1 2 3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot as P  # noqa: E402

SYSTEM_T = ("You match spacecraft fault evidence to a procedure for ground operators. Use only the cited lines "
            "given. First call search_procedures once with the fault id and the key symptom words. Then return "
            "JSON with: procedure (the result whose symptoms match the cited lines, or NONE if none matches) and "
            "summary (at most 160 characters: what happened and the likely cause, quoting names and values "
            "exactly as they appear in the cited lines). Do not recommend actions.")
TOOLS = [{"type": "function", "function": {
    "name": "search_procedures",
    "description": "Search the spacecraft procedure library. Returns up to 3 procedures with their symptoms.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}]


def post(url, payload):
    import urllib.error
    import urllib.request
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            return json.loads(r.read()), None
    except urllib.error.HTTPError as e:
        return None, f"HTTP {e.code}: {e.read().decode(errors='replace')[:400]}"
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"[:400]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--max-tokens", type=int, default=8192)
    a = ap.parse_args()
    url = a.server.rstrip("/")
    backend = P.ServerBackend(url, model_file=a.model_file)
    cfg = P.Config(startup_selftest=False, budget_tokenizer="server")
    pipe = P.Pipeline(cfg, backend, server_url=url)
    window, truth = P.make_window(1000)
    window["window_id"] = "CANARY"
    ctx = P.transform(P.validate(window, pipe.icd, cfg.c1_physical_ranges), pipe.icd, cfg, pipe.budget_tok.count)
    gt_r, gt_c = set(truth["gt_log_rids"]), set(truth["gt_channels"])
    cited = [ln for ln in ctx.lines if ln.id == ctx.trigger_id or (ln.prov[0] == "log" and gt_r & set(ln.prov[1:]))
             or (ln.prov[0] == "tlm" and ln.prov[1] in gt_c)]
    trig = ctx.trigger
    user = (f"FDIR {trig['fault_id']} SEV{trig['severity']} {trig['subsystem']}: {trig['msg']}\n"
            "CITED LINES (T = seconds from trigger):\n" + "\n".join(ln.render() for ln in cited))
    cited_text = " ".join(f"{ln.src} {ln.lvl} {ln.msg}" for ln in cited)
    runs = []
    for seed in a.seeds:
        msgs = [{"role": "system", "content": SYSTEM_T}, {"role": "user", "content": user}]
        rec = {"seed": seed}
        out, err = post(url, {"messages": msgs, "tools": TOOLS, "seed": seed, "max_tokens": a.max_tokens, "cache_prompt": False})
        if err:
            rec["first_call_error"] = err
            runs.append(rec)
            print(json.dumps(rec), flush=True)
            continue
        ch = out["choices"][0]
        m = ch["message"]
        calls = m.get("tool_calls") or []
        rec.update(finish_1=ch.get("finish_reason"), tokens_1=(out.get("usage") or {}).get("completion_tokens"),
                   native_tool_calls=[{"name": c["function"]["name"], "arguments": c["function"]["arguments"]} for c in calls],
                   content_1=(m.get("content") or "")[:300], reasoning_chars_1=len(m.get("reasoning_content") or ""),
                   tool_text_in_content=("search_procedures" in (m.get("content") or "")) and not calls)
        query = None
        if calls:
            try:
                args = calls[0]["function"]["arguments"]
                query = (json.loads(args) if isinstance(args, str) else args).get("query")
            except Exception:  # noqa: BLE001
                query = None
        rec["query"] = query
        cands = pipe.index.search(set(P.analyze(query)), 3) if isinstance(query, str) else P.d_candidates(pipe.index, trig, cited, 3)
        rec["tool_result_ids"] = [c[0] for c in cands]
        tool_content = json.dumps([{"id": c[0], "title": c[2], "symptoms": c[3]} for c in cands], separators=(",", ":"))
        assistant = {"role": "assistant", "content": m.get("content") or ""}
        if calls:
            assistant["tool_calls"] = calls
        tool_msg = {"role": "tool", "content": tool_content}
        if calls and calls[0].get("id"):
            tool_msg["tool_call_id"] = calls[0]["id"]
        out2, err2 = post(url, {"messages": msgs + [assistant, tool_msg], "tools": TOOLS, "seed": seed,
                                "max_tokens": a.max_tokens, "cache_prompt": False})
        if err2:
            rec["second_call_error"] = err2
        else:
            ch2 = out2["choices"][0]
            content2 = ch2["message"].get("content") or ""
            obj = P.first_json_object(content2)
            proc, summ = (obj or {}).get("procedure"), (obj or {}).get("summary")
            rec.update(finish_2=ch2.get("finish_reason"), tokens_2=(out2.get("usage") or {}).get("completion_tokens"),
                       second_tool_calls=len(ch2["message"].get("tool_calls") or []), content_2=content2[:400],
                       final_json=obj is not None and "procedure" in obj and "summary" in obj,
                       proc_right=proc == truth["procedure"],
                       summary_ok=isinstance(summ, str) and 20 <= len(summ) <= 160 and P.PRINTABLE.match(summ) is not None,
                       grounding=bool(isinstance(summ, str) and P.grounded(summ, cited_text, trig)))
        runs.append(rec)
        print(json.dumps(rec), flush=True)
    out_dir = P.ROOT / "results" / "pilot" / a.label
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "probe_tools.json").write_text(json.dumps({"build_info": backend.build_info, "user_text": user,
                                                          "truth_procedure": truth["procedure"], "runs": runs}, indent=1),
                                              encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
