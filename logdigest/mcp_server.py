"""Telemetry-dictionary MCP server (JSON-RPC 2.0 over HTTP).

Exposes two read-only tools to agents:
  lookup_channel(mnemonic)        exact lookup of one channel's dictionary chunk
  search_dictionary(query, k=3)   BM25 search over all chunks

Failure-injection knobs (used by scripts/inject_*.py, never in normal runs):
  --delay-ms N      sleep N ms before answering tools/call (transient infra)
  --poison FILE     JSON {mnemonic: replacement_text}; overrides chunks (semantic)
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KB_PATH = ROOT / "kb" / "telemetry_dictionary.md"

TOKEN = re.compile(r"[A-Za-z0-9_]+")


def load_chunks(path: Path = KB_PATH) -> dict[str, str]:
    """One chunk per '## MNEMONIC' section (structure-aware chunking)."""
    chunks: dict[str, str] = {}
    current = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            current = line[3:].strip()
            chunks[current] = ""
        elif current:
            chunks[current] += line + "\n"
    return {k: v.strip() for k, v in chunks.items()}


class BM25:
    def __init__(self, docs: dict[str, str], k1: float = 1.2, b: float = 0.75):
        self.ids = list(docs)
        self.toks = [self._tok(k + " " + docs[k]) for k in self.ids]
        self.k1, self.b = k1, b
        self.avg = sum(map(len, self.toks)) / max(1, len(self.toks))
        self.df: dict[str, int] = {}
        for t in self.toks:
            for w in set(t):
                self.df[w] = self.df.get(w, 0) + 1

    @staticmethod
    def _tok(s: str) -> list[str]:
        return [w.lower() for w in TOKEN.findall(s)]

    def search(self, query: str, k: int = 3) -> list[tuple[str, float]]:
        q = self._tok(query)
        n = len(self.ids)
        scores = []
        for i, toks in enumerate(self.toks):
            s = 0.0
            for w in q:
                if w not in self.df:
                    continue
                tf = toks.count(w)
                idf = math.log(1 + (n - self.df[w] + 0.5) / (self.df[w] + 0.5))
                s += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * len(toks) / self.avg))
            scores.append((self.ids[i], s))
        scores.sort(key=lambda x: -x[1])
        return [x for x in scores[:k] if x[1] > 0]


TOOLS = [
    {
        "name": "lookup_channel",
        "description": "Return the telemetry dictionary entry (units, limits, fault meaning) for one channel mnemonic.",
        "inputSchema": {"type": "object", "properties": {"mnemonic": {"type": "string"}}, "required": ["mnemonic"]},
    },
    {
        "name": "search_dictionary",
        "description": "BM25 search over the telemetry dictionary. Returns up to k entries.",
        "inputSchema": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "k": {"type": "integer", "default": 3}},
            "required": ["query"],
        },
    },
]


def make_handler(chunks: dict[str, str], delay_ms: int):
    index = BM25(chunks)

    def call_tool(name: str, args: dict) -> dict:
        if name == "lookup_channel":
            m = str(args.get("mnemonic", "")).strip().upper()
            if m not in chunks:
                return {"isError": True, "content": [{"type": "text", "text": f"unknown channel {m}"}]}
            return {"content": [{"type": "text", "text": f"## {m}\n{chunks[m]}"}]}
        if name == "search_dictionary":
            hits = index.search(str(args.get("query", "")), int(args.get("k", 3)))
            text = "\n\n".join(f"## {h}\n{chunks[h]}" for h, _ in hits) or "no results"
            return {"content": [{"type": "text", "text": text}]}
        return {"isError": True, "content": [{"type": "text", "text": f"unknown tool {name}"}]}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # keep stdout clean
            pass

        def do_POST(self):
            if self.path != "/mcp":
                self.send_error(404)
                return
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            rid, method, params = req.get("id"), req.get("method"), req.get("params") or {}
            if method == "initialize":
                result = {
                    "protocolVersion": "2025-06-18",
                    "serverInfo": {"name": "telemetry-dictionary", "version": "1.0"},
                    "capabilities": {"tools": {}},
                }
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                if delay_ms:
                    time.sleep(delay_ms / 1000)
                result = call_tool(params.get("name", ""), params.get("arguments") or {})
            else:
                body = {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "method not found"}}
                return self._send(body)
            self._send({"jsonrpc": "2.0", "id": rid, "result": result})

        def _send(self, body: dict):
            data = json.dumps(body).encode()
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass  # client gave up (timeout injection)

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--delay-ms", type=int, default=0)
    ap.add_argument("--poison", type=Path)
    a = ap.parse_args()
    chunks = load_chunks()
    if a.poison:
        chunks.update(json.loads(a.poison.read_text(encoding="utf-8")))
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(chunks, a.delay_ms))
    print(f"telemetry-dictionary MCP server on http://{a.host}:{a.port}/mcp "
          f"(delay={a.delay_ms}ms, poison={bool(a.poison)})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
