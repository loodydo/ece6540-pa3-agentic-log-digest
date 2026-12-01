"""Probe: can this llama-server cap the thinking per request and still give a complete answer?

Route N of the token-budget build needs all three: (a) a budget set per request, (b) thinking
that ends at about the budget, (c) an answer that then follows under the response_format
schema and finishes with "stop". This sends the same question with three candidate request
fields and a budget of 80 tokens, and reports for each how many thinking tokens came back.
Report only.

    python scripts/pilot/probe_budget.py --server http://127.0.0.1:8080
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request

BUDGET = 80
MESSAGES = [
    {"role": "system", "content": "Reason carefully and at length before you answer."},
    {"role": "user", "content": "List every prime number below 80 and check each one by trial division. "
                                "Then return JSON with the field count: how many there are."},
]
SCHEMA = {"type": "object", "properties": {"count": {"type": "integer"}}, "required": ["count"],
          "additionalProperties": False}


def post(url: str, payload: dict):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            return json.loads(r.read()), None
    except urllib.error.HTTPError as e:
        return None, f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}"
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"[:300]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--fields", nargs="+", default=["reasoning_budget", "thinking_budget_tokens", "reasoning_budget_tokens"])
    a = ap.parse_args()
    url = a.server.rstrip("/")
    out = {}
    for field in a.fields:
        payload = {"messages": MESSAGES, "seed": 1, "max_tokens": 700, "cache_prompt": False, field: BUDGET,
                   "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": SCHEMA}}}
        res, err = post(url + "/v1/chat/completions", payload)
        if err:
            out[field] = {"error": err}
        else:
            ch = res["choices"][0]
            reasoning = ch["message"].get("reasoning_content") or ""
            tok, _ = post(url + "/tokenize", {"content": reasoning, "add_special": False})
            n_think = len(tok["tokens"]) if tok else None
            content = ch["message"].get("content") or ""
            try:
                valid = isinstance(json.loads(content).get("count"), int)
            except ValueError:
                valid = False
            out[field] = {"thinking_tokens": n_think, "completion_tokens": (res.get("usage") or {}).get("completion_tokens"),
                          "finish": ch.get("finish_reason"), "answer": content[:120], "answer_valid": valid,
                          "thinking_tail": reasoning[-160:],
                          "capped": n_think is not None and n_think <= BUDGET + 40}
        print(field, "->", json.dumps(out[field]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
