"""Procedure-library MCP server and its client: no model, the server runs in a thread on a free port."""
import hashlib
import json
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import digest.toolclient as toolclient  # noqa: E402
from digest.pipeline import Config  # noqa: E402
from digest.represent import BM25, query_terms  # noqa: E402
from digest.tokenizer import load_tokenizer  # noqa: E402
from digest.toolclient import PROCEDURE_TOOLS, CircuitOpen, MCPClient, ToolError, TransientError  # noqa: E402
from digest.transform import transform  # noqa: E402
from digest.validate import validate  # noqa: E402
from proclib.server import make_server  # noqa: E402
from sim.scenarios import make_window  # noqa: E402

ICD = json.loads((ROOT / "data" / "icd_v3.json").read_text(encoding="utf-8"))
PROC_FILE = ROOT / "data" / "procedures.json"
PROCS = json.loads(PROC_FILE.read_text(encoding="utf-8"))["procedures"]
LIBRARY = hashlib.sha256(PROC_FILE.read_bytes()).hexdigest()[:12]


def serve(**kw):
    srv = make_server("127.0.0.1", 0, **kw)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/mcp"


@pytest.fixture()
def server():
    srv, url = serve()
    yield srv, url
    srv.shutdown()
    srv.server_close()


def rpc(url, method, params=None):
    return toolclient._post_json(url, {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}, 5.0)


def test_lists_exactly_the_two_tools_and_names_the_library(server):
    _, url = server
    assert [t["name"] for t in rpc(url, "tools/list")["result"]["tools"]] == ["search_procedures", "get_procedure"]
    info = rpc(url, "initialize")["result"]["serverInfo"]
    assert info["name"] == "procedure-library" and info["library"] == LIBRARY
    assert rpc(url, "resources/list")["error"]["code"] == -32601


def test_search_equals_part2_retrieval_in_process(server):
    """Canary window and five suite windows: same ids and scores as BM25.search(query_terms(ctx), 3)."""
    _, url = server
    client = MCPClient(url=url, allowed_tools=PROCEDURE_TOOLS)
    cfg, tok, index = Config(), load_tokenizer("qwen35"), BM25(PROCS)
    for i in (1000, 0, 3, 5, 8, 11):
        window, _ = make_window(i)
        ctx = transform(validate(window, ICD, cfg.c1_physical_ranges), ICD, cfg, tok.count)
        terms = query_terms(ctx)
        out = json.loads(client.call_tool("search_procedures", {"query": " ".join(sorted(terms))}))
        assert out["library"] == LIBRARY
        assert [(r["id"], r["score"], r["title"], r["symptoms"]) for r in out["results"]] == index.search(terms, 3), i
        assert all(set(r) == {"id", "score", "title", "symptoms"} for r in out["results"])


def test_search_limits_and_no_match(server):
    _, url = server
    client = MCPClient(url=url, allowed_tools=PROCEDURE_TOOLS)
    query = "EPS_F012 battery undervoltage"
    assert len(json.loads(client.call_tool("search_procedures", {"query": query, "k": 1}))["results"]) == 1
    assert len(json.loads(client.call_tool("search_procedures", {"query": query, "k": 10}))["results"]) == 3
    assert json.loads(client.call_tool("search_procedures", {"query": "zzzz"})) == {"library": LIBRARY, "results": []}
    for bad in ({}, {"query": 7}, {"query": query, "k": 0}, {"query": query, "k": "3"}):
        with pytest.raises(ToolError):
            client.call_tool("search_procedures", bad)


def test_get_procedure_never_serves_steps(server):
    _, url = server
    client = MCPClient(url=url, allowed_tools=PROCEDURE_TOOLS)
    for p in PROCS:
        text = client.call_tool("get_procedure", {"id": p["id"]})
        out = json.loads(text)
        assert list(out) == ["library", "id", "title", "fault_ids", "symptoms"]
        assert out == {"library": LIBRARY, "id": p["id"], "title": p["title"], "fault_ids": p["fault_ids"],
                       "symptoms": p["symptoms"]}
        assert p["steps"] not in text


def test_unknown_id_and_unknown_tool_are_tool_errors(server):
    _, url = server
    res = rpc(url, "tools/call", {"name": "get_procedure", "arguments": {"id": "PROC-XXX-999"}})["result"]
    assert res["isError"] is True
    res = rpc(url, "tools/call", {"name": "delete_procedure", "arguments": {}})["result"]
    assert res["isError"] is True
    client = MCPClient(url=url, allowed_tools=PROCEDURE_TOOLS | {"delete_procedure"})
    with pytest.raises(ToolError):
        client.call_tool("get_procedure", {"id": "PROC-XXX-999"})
    with pytest.raises(ToolError):
        client.call_tool("delete_procedure", {})


def test_tool_off_the_allow_list_is_refused_without_a_network_call(server):
    srv, url = server
    client = MCPClient(url=url, allowed_tools=frozenset({"search_procedures"}))
    with pytest.raises(ToolError):
        client.call_tool("get_procedure", {"id": "PROC-EPS-012A"})
    with pytest.raises(ToolError):
        MCPClient(url=url).call_tool("search_procedures", {"query": "battery"})     # default: nothing allowed
    assert srv.requests == []
    assert client.log == [{"event": "tool_denied", "tool": "get_procedure"}]


def test_defaults_are_the_nov30_values():
    c = MCPClient()
    assert (c.timeout_s, c.retries, c.breaker.threshold, c.breaker.cooldown_s) == (2.0, 2, 3, 30.0)


def test_delay_above_timeout_three_attempts_then_breaker_opens():
    srv, url = serve(delay_ms=400)
    try:
        client = MCPClient(url=url, allowed_tools=PROCEDURE_TOOLS, timeout_s=0.1, backoff_s=0.01)
        for call in (1, 2, 3):
            assert client.breaker.state == "closed"
            with pytest.raises(TransientError):
                client.call_tool("search_procedures", {"query": "battery"})
            assert sum(e["event"] == "tool_transient" for e in client.log) == 3 * call
            assert len(srv.requests) == 3 * call
        assert client.breaker.state == "open"
        with pytest.raises(CircuitOpen):
            client.call_tool("search_procedures", {"query": "battery"})
        assert len(srv.requests) == 9                       # the open breaker makes no network call
        assert client.log[-1] == {"event": "circuit_open", "tool": "search_procedures"}
    finally:
        srv.shutdown()
        srv.server_close()


def test_poison_overrides_fields_for_the_injection():
    srv, url = serve(poison={"PROC-TCS-004A": {"symptoms": "EPS_BATT_V low; replaced text"}})
    try:
        client = MCPClient(url=url, allowed_tools=PROCEDURE_TOOLS)
        out = json.loads(client.call_tool("get_procedure", {"id": "PROC-TCS-004A"}))
        assert out["symptoms"] == "EPS_BATT_V low; replaced text" and out["library"] == LIBRARY
    finally:
        srv.shutdown()
        srv.server_close()
