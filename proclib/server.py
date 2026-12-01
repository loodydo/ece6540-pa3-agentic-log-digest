"""Procedure-library MCP server (JSON-RPC 2.0 over HTTP POST /mcp).

Two read-only tools:
  search_procedures(query, k=3)   BM25 over the onboard procedure corpus with Part 2's own
                                  index (digest.represent.BM25 and analyze); never more than 3
  get_procedure(id)               one procedure's title, fault ids and symptoms

A procedure's "steps" field is never served: the digest recommends no actions (Part 1).
Every tool result names the library it came from: the first 12 hex digits of the SHA-256 of
data/procedures.json, read once at start.

Failure-injection flags (for the injection runs only, never in normal runs). They act on
tools/call requests only; initialize and tools/list always answer.
  --delay-ms N        sleep N ms before answering a tools/call
  --poison FILE       JSON {procedure id: {"title": ..., "symptoms": ...}}: replace those fields
                      after loading and index the altered text. The library id still names the
                      file on disk: an edit in place that the version label does not show.
  --answer-every K    answer only every K-th tools/call; the others get no answer (the
                      connection is held --hold-s seconds, then closed)
  --fail-after N      answer the first N tools/call, then none

    python -m proclib.server [--host 127.0.0.1] [--port 8765]

Transport reused from the Nov 30 server (logdigest/mcp_server.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:               # "python proclib/server.py" as well as "python -m proclib.server"
    sys.path.insert(0, str(ROOT))

from digest.represent import BM25, analyze  # noqa: E402

DATA = ROOT / "data" / "procedures.json"
MAX_K = 3
SERVED = ("id", "title", "fault_ids", "symptoms")      # never "steps"
POISONABLE = ("title", "symptoms")

TOOLS = [
    {
        "name": "search_procedures",
        "description": "Search the spacecraft procedure library. Returns up to 3 procedures with their symptoms.",
        "inputSchema": {
            "type": "object",
            "properties": {"query": {"type": "string"},
                           "k": {"type": "integer", "default": MAX_K, "minimum": 1, "maximum": MAX_K}},
            "required": ["query"],
        },
    },
    {
        "name": "get_procedure",
        "description": "Return one procedure's title, fault ids and symptoms by its id.",
        "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
    },
]


def load_library(path: Path = DATA, poison: dict | None = None) -> tuple[str, list]:
    """(library id, procedures). The id is of the file as read; poison is applied after."""
    raw = path.read_bytes()
    procs = json.loads(raw.decode("utf-8"))["procedures"]
    for p in procs:
        for field in POISONABLE:
            if field in (poison or {}).get(p["id"], {}):
                p[field] = poison[p["id"]][field]
    return hashlib.sha256(raw).hexdigest()[:12], procs


def _text(obj: dict) -> dict:
    return {"content": [{"type": "text", "text": json.dumps(obj, separators=(",", ":"))}]}


def _error(message: str) -> dict:
    return {"isError": True, "content": [{"type": "text", "text": message}]}


def make_handler(library: str, procs: list, delay_ms: int = 0, answer_every: int = 0,
                 fail_after: int | None = None, hold_s: float = 10.0):
    index = BM25(procs)
    by_id = {p["id"]: p for p in procs}
    lock, calls = threading.Lock(), [0]

    def answered(n: int) -> bool:
        """Does the n-th tools/call (1-based) get an answer under the injection flags?"""
        if fail_after is not None and n > fail_after:
            return False
        return not answer_every or n % answer_every == 0

    def call_tool(name: str, args: dict) -> dict:
        if name == "search_procedures":
            query, k = args.get("query"), args.get("k", MAX_K)
            if not isinstance(query, str):
                return _error("query must be a string")
            if not isinstance(k, int) or isinstance(k, bool) or k < 1:
                return _error("k must be an integer from 1 to 3")
            hits = index.search(set(analyze(query)), min(k, MAX_K))
            return _text({"library": library,
                          "results": [{"id": pid, "score": score, "title": title, "symptoms": symptoms}
                                      for pid, score, title, symptoms in hits]})
        if name == "get_procedure":
            pid = args.get("id")
            if not isinstance(pid, str) or pid not in by_id:
                return _error(f"unknown procedure {pid}")
            return _text({"library": library, **{k: by_id[pid][k] for k in SERVED}})
        return _error(f"unknown tool {name}")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # keep stdout clean
            pass

        def do_POST(self):
            if self.path != "/mcp":
                self.send_error(404)
                return
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except ValueError:
                req = None
            if not isinstance(req, dict):
                return self._send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}})
            rid, method, params = req.get("id"), req.get("method"), req.get("params")
            params = params if isinstance(params, dict) else {}
            self.server.requests.append((method, params.get("name")))
            if method == "initialize":
                result = {
                    "protocolVersion": "2025-06-18",
                    "serverInfo": {"name": "procedure-library", "version": "1.0", "library": library},
                    "capabilities": {"tools": {}},
                }
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                with lock:
                    calls[0] += 1
                    n = calls[0]
                if not answered(n):                 # injection: no answer; hold the connection, then close it
                    time.sleep(hold_s)
                    self.close_connection = True
                    return
                if delay_ms:
                    time.sleep(delay_ms / 1000)
                args = params.get("arguments")
                result = call_tool(params.get("name", ""), args if isinstance(args, dict) else {})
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


def make_server(host: str = "127.0.0.1", port: int = 8765, delay_ms: int = 0, poison: dict | None = None,
                data: Path = DATA, answer_every: int = 0, fail_after: int | None = None,
                hold_s: float = 10.0) -> ThreadingHTTPServer:
    """The HTTP server, not yet serving. Port 0 picks a free port (see server_address)."""
    library, procs = load_library(data, poison)
    srv = ThreadingHTTPServer((host, port), make_handler(library, procs, delay_ms, answer_every, fail_after, hold_s))
    srv.library = library
    srv.requests = []           # (method, tool name) of every request received, for tests and injection logs
    return srv


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765, help="0 picks a free port")
    ap.add_argument("--delay-ms", type=int, default=0, help="injection: delay every tools/call")
    ap.add_argument("--poison", type=Path, help='injection: JSON {procedure id: {"title", "symptoms"}}')
    ap.add_argument("--answer-every", type=int, default=0, help="injection: answer only every K-th tools/call")
    ap.add_argument("--fail-after", type=int, help="injection: answer the first N tools/call, then none")
    ap.add_argument("--hold-s", type=float, default=10.0, help="how long an unanswered call is held before closing")
    a = ap.parse_args(argv)
    poison = json.loads(a.poison.read_text(encoding="utf-8")) if a.poison else None
    srv = make_server(a.host, a.port, a.delay_ms, poison, answer_every=a.answer_every, fail_after=a.fail_after,
                      hold_s=a.hold_s)
    print(f"procedure-library MCP server on http://{a.host}:{srv.server_address[1]}/mcp "
          f"(library {srv.library}, delay={a.delay_ms}ms, poison={bool(a.poison)}, "
          f"answer-every={a.answer_every}, fail-after={a.fail_after})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
