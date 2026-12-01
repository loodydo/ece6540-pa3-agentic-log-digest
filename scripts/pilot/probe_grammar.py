"""Probe (step 1g): can this llama-server constrain the answer AFTER a thinking block?

Canary window, the Part 2 prompt, thinking left on, seed 1, server sampling defaults.  Five
requests; each records the thinking length, the answer and whether the answer is in the form
the constraint allows.  Report only: nothing is built on it.

  1  chat endpoint, "grammar" field (the Part 2 grammar)
  2  chat endpoint, response_format json_schema (the Part 2 schema)
  3  as 2, with one extra required field the prompt never mentions ("marker": "Q7"); if the
     answer carries it, the schema was enforced on the answer and not merely followed
  4  completion endpoint with the chat template applied by the server, and a lazy grammar that
     starts at "</think>" (the Part 2 grammar after it)
  5  as 4, with "</think>" also listed in preserved_tokens (the server asks for that)

    python scripts/pilot/probe_grammar.py --server URL --model-file GGUF --label 4b
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot as P  # noqa: E402


def post(url: str, payload: dict, timeout: float = 1800.0):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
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
    ap.add_argument("--max-tokens", type=int, default=8192)
    a = ap.parse_args()
    url = a.server.rstrip("/")
    backend = P.ServerBackend(url, model_file=a.model_file)
    cfg = P.Config(startup_selftest=False, budget_tokenizer="server")
    pipe = P.Pipeline(cfg, backend, server_url=url)
    window, truth = P.make_window(1000)
    window["window_id"] = "CANARY"
    ctx = P.transform(P.validate(window, pipe.icd, cfg.c1_physical_ranges), pipe.icd, cfg, pipe.budget_tok.count)
    prompt = P.represent(ctx, pipe.index, cfg, pipe.budget_tok.count, pipe.budget_tok.fingerprint, backend.fingerprint)

    def judge(content: str, reasoning: str, tokens, finish) -> dict:
        try:
            P.postprocess(P.RawOutput(content, tokens or 0, "stop"), prompt, ctx)
            c4 = "ok"
        except P.ContractViolation as e:
            c4 = "FAIL:" + e.code
        compact = content.startswith('{"evidence":["L') and "\n" not in content and '", "' not in content
        return {"thinking_chars": len(reasoning), "thinking_head": reasoning[:200], "tokens": tokens, "finish": finish,
                "answer": content[:400], "passes_part2_c4": c4, "compact_grammar_form": compact}

    results = {}
    marked = json.loads(json.dumps(prompt.schema))
    marked["properties"]["marker"] = {"type": "string", "const": "Q7"}
    marked["required"] = marked["required"] + ["marker"]
    chat_tries = {
        "1 chat, grammar field": {"grammar": prompt.grammar},
        "2 chat, response_format json_schema": {"response_format": {"type": "json_schema", "json_schema": {
            "name": "digest", "strict": True, "schema": prompt.schema}}},
        "3 chat, json_schema with an unprompted marker field": {"response_format": {"type": "json_schema", "json_schema": {
            "name": "digest", "strict": True, "schema": marked}}},
    }
    for name, extra in chat_tries.items():
        t0 = time.perf_counter()
        r = P.chat(url, {"messages": prompt.messages, "seed": 1, "max_tokens": a.max_tokens, "cache_prompt": False, **extra})
        if "error" in r:
            results[name] = {"error": r["error"]}
        else:
            results[name] = judge(r["content"], r["reasoning"], r["tokens"], r["finish"])
            if name.startswith("3"):
                obj = P.first_json_object(r["content"]) or {}
                results[name]["marker_present"] = obj.get("marker") == "Q7"
        results[name]["seconds"] = round(time.perf_counter() - t0, 1)
        print(name, "->", json.dumps(results[name]), flush=True)

    tmpl, err = post(url + "/apply-template", {"messages": prompt.messages})
    raw_prompt = None if err else tmpl["prompt"]
    grammar = 'root ::= "</think>" "\\n"{0,2} answer\n' + prompt.grammar.replace("root ::=", "answer ::=", 1)
    lazy_tries = {
        "4 completion, lazy grammar from </think>": {},
        "5 as 4, with </think> listed in preserved_tokens": {"preserved_tokens": ["</think>"]},
    }
    for name, extra in lazy_tries.items():
        t0 = time.perf_counter()
        if err:
            results[name] = {"error": "apply-template: " + err}
        else:
            out, e2 = post(url + "/completion", {"prompt": raw_prompt, "seed": 1, "n_predict": a.max_tokens,
                                                 "cache_prompt": False, "grammar": grammar, "grammar_lazy": True,
                                                 "grammar_triggers": [{"type": 1, "value": "</think>"}], **extra})
            if e2:
                results[name] = {"error": e2, "prompt_tail": raw_prompt[-60:]}
            else:
                text = out.get("content") or ""
                think, sep, answer = text.partition("</think>")
                results[name] = judge(answer.strip() if sep else "", think if sep else text, out.get("tokens_predicted"),
                                      "length" if out.get("stop_type") == "limit" or out.get("truncated") else "stop")
                results[name].update(end_of_thinking_seen=bool(sep), prompt_tail=raw_prompt[-60:], text_tail=text[-300:])
        results[name]["seconds"] = round(time.perf_counter() - t0, 1)
        print(name, "->", json.dumps(results[name]), flush=True)

    out_dir = P.ROOT / "results" / "pilot" / a.label
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "probe_grammar.json").write_text(json.dumps({"build_info": backend.build_info, "seed": 1,
                                                            "max_tokens": a.max_tokens, "results": results}, indent=1),
                                                encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
