"""TEST DOUBLE ONLY. A rule-based stand-in for an OpenAI-compatible LLM server so the plumbing
(handoffs, MCP calls, retries, verifier, fallback) can be tested without a GPU. Never used for
reported results: results/ always come from a real model (see README)."""
import json, re, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, __import__("os").path.dirname(__file__) + "/..")
from logdigest.agents import parse_line, parse_limits, status_from_limits

def answer(system, user):
    if "Triage agent" in system:
        rows = [l.split(": ", 1) for l in user.splitlines() if ": " in l]
        by = {}
        for lid, ln in rows:
            p = parse_line(ln)
            if p and p["value"] is not None:
                by.setdefault(p["channel"], []).append((lid, p["value"]))
        ch = max(by, key=lambda c: (len(by[c]) > 1 and by[c][0][1] != by[c][-1][1], len(by[c])))
        return {"channel": ch, "evidence": [i for i, _ in by[ch]], "observation": f"{ch} changing", "confidence": "HIGH"}
    if "tool_calls" in system:
        ch = json.loads(user)["channel"]
        return {"tool_calls": [{"name": "lookup_channel", "arguments": {"mnemonic": ch}}]}
    if user.startswith("Facts:"):
        f = dict(kv.split("=") for kv in user.splitlines()[0][7:].split())
        return {"digest": f"{f['channel']} at {f['value']} {f['unit']} is {f['status']}."}
    ev = [parse_line(l) for l in user.split("\n\n")[0].splitlines()[1:]]
    p = ev[-1]; lim = parse_limits(user); v = p["value"]
    if p["unit"] == "F" and lim.get("convert_from_F"): v = round((v - 32) * 5 / 9, 1)
    st = status_from_limits(v, lim, user.splitlines())
    return {"value": v, "unit": lim.get("unit"), "status": st,
            "digest": f"{p['channel']} at {v} {lim.get('unit')} is {st}.", "confidence": "HIGH"}

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        m = b["messages"]
        try:
            out = answer(m[0]["content"], m[1]["content"])
        except Exception:
            out = {"ok": True}
        data = json.dumps({"choices": [{"message": {"content": json.dumps(out)}}]}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8081), H).serve_forever()
