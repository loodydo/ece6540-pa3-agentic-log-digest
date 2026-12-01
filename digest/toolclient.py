"""Client for the procedure-library MCP server (JSON-RPC 2.0 over HTTP POST).

Copied from the Nov 30 client (logdigest/clients.py): a tool allow-list per agent, a 2 s
timeout, 3 attempts with exponential backoff and jitter, and a circuit breaker that opens
after 3 failed calls and lets one probe through after 30 s.

An agent gets a client with exactly the tools it may call; the default allows none.
"""
from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

PROCEDURE_TOOLS = frozenset({"search_procedures", "get_procedure"})


class ToolError(Exception):
    """Permanent tool error (bad arguments, unknown procedure, tool not allowed). Not retried."""


class TransientError(Exception):
    """Timeout / connection refused / 5xx. Retried with backoff."""


class CircuitOpen(Exception):
    pass


def _post_json(url: str, body: dict, timeout: float, headers: dict | None = None) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        err = (TransientError if e.code >= 500 or e.code == 429 else ToolError)(f"HTTP {e.code}")
        err.http_code = e.code
        raise err from e
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
        raise TransientError(f"{type(e).__name__}: {getattr(e, 'reason', e)}") from e
    except json.JSONDecodeError as e:
        raise ToolError(f"non-JSON response: {e}") from e


@dataclass
class CircuitBreaker:
    """Opens after `threshold` consecutive failed calls; half-opens after `cooldown_s`."""
    threshold: int = 3
    cooldown_s: float = 30.0
    failures: int = 0
    opened_at: float | None = None

    def allow(self) -> bool:
        if self.opened_at is None:
            return True
        if time.monotonic() - self.opened_at >= self.cooldown_s:
            return True  # half-open: let one probe through
        return False

    def record(self, ok: bool):
        if ok:
            self.failures, self.opened_at = 0, None
        else:
            self.failures += 1
            if self.failures >= self.threshold:
                self.opened_at = time.monotonic()

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "half-open" if self.allow() else "open"


@dataclass
class MCPClient:
    url: str = field(default_factory=lambda: os.environ.get("MCP_URL", "http://127.0.0.1:8765/mcp"))
    timeout_s: float = 2.0
    retries: int = 2               # 3 attempts total
    backoff_s: float = 0.25        # 0.25, 0.5 (+ jitter)
    breaker: CircuitBreaker = field(default_factory=CircuitBreaker)
    allowed_tools: frozenset = frozenset()      # per agent; nothing is allowed unless listed
    log: list = field(default_factory=list)
    _id: int = 0

    def _rpc(self, method: str, params: dict) -> dict:
        self._id += 1
        resp = _post_json(self.url, {"jsonrpc": "2.0", "id": self._id, "method": method, "params": params},
                          self.timeout_s)
        if "error" in resp:
            raise ToolError(resp["error"].get("message", "rpc error"))
        return resp["result"]

    def call_tool(self, name: str, arguments: dict) -> str:
        if name not in self.allowed_tools:
            self.log.append({"event": "tool_denied", "tool": name})
            raise ToolError(f"tool {name} is not allowed for this agent")
        if not self.breaker.allow():
            self.log.append({"event": "circuit_open", "tool": name})
            raise CircuitOpen("procedure-library circuit is open")
        last = None
        for attempt in range(self.retries + 1):
            t0 = time.monotonic()
            try:
                res = self._rpc("tools/call", {"name": name, "arguments": arguments})
                self.breaker.record(True)
                text = "\n".join(c.get("text", "") for c in res.get("content", []))
                self.log.append({"event": "tool_ok", "tool": name, "args": arguments, "attempt": attempt + 1,
                                 "ms": round((time.monotonic() - t0) * 1000)})
                if res.get("isError"):
                    raise ToolError(text)
                return text
            except TransientError as e:
                last = e
                self.log.append({"event": "tool_transient", "tool": name, "attempt": attempt + 1, "error": str(e)})
                if attempt < self.retries:
                    time.sleep(self.backoff_s * (2 ** attempt) * (1 + random.random() * 0.2))
        self.breaker.record(False)
        self.log.append({"event": "tool_failed", "tool": name, "breaker": self.breaker.state})
        raise last
