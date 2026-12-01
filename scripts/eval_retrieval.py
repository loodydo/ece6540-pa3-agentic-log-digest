"""Retrieval evaluation for the dictionary search tool (BM25). No LLM needed.

For every eval case whose fault channel is in the dictionary, two queries are scored against the gold chunk:
  mnemonic  the channel name (what the Context agent normally asks for)
  prose     the case's plain-language fault note (no mnemonic in it)
Reports recall@1, recall@3 and nDCG@3.   python scripts/eval_retrieval.py
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from logdigest.mcp_server import BM25, load_chunks  # noqa: E402

chunks = load_chunks()
index = BM25(chunks)
cases = [c for c in json.loads((ROOT / "data" / "cases.json").read_text(encoding="utf-8"))
         if c["expected"]["channel"] in chunks]


def metrics(queries):
    r1 = r3 = ndcg = 0.0
    for q, gold in queries:
        hits = [h for h, _ in index.search(q, 3)]
        r1 += hits[:1] == [gold]
        r3 += gold in hits
        ndcg += 1 / math.log2(hits.index(gold) + 2) if gold in hits else 0
    n = len(queries)
    return {"n": n, "recall@1": round(r1 / n, 2), "recall@3": round(r3 / n, 2), "nDCG@3": round(ndcg / n, 2)}


out = {"mnemonic": metrics([(c["expected"]["channel"], c["expected"]["channel"]) for c in cases]),
       "prose": metrics([(c["note"], c["expected"]["channel"]) for c in cases])}
print(json.dumps(out, indent=2))
