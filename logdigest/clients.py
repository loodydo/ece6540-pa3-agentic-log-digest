"""Network clients: MCP (JSON-RPC over HTTP) with retry + circuit breaker, and an
OpenAI-compatible LLM client (llama.cpp server, Ollama, LM Studio, vLLM...)."""
from __future__ import annotations

import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field


class ToolError(Exception):
    """Permanent tool error (bad arguments, unknown channel). Not retried."""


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
    allowed_tools: frozenset = frozenset({"lookup_channel", "search_dictionary"})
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
            raise CircuitOpen("telemetry-dictionary circuit is open")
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


THINK_RE = re.compile(r"<think>.*?</think>", re.S)


@dataclass
class LLMClient:
    """OpenAI-compatible chat client. If the server rejects the request shape (HTTP 400/422/5xx), it steps
    down to a simpler shape and remembers what worked: JSON response_format -> plain -> system merged
    into the user turn (for chat templates without a system role)."""
    base_url: str = field(default_factory=lambda: os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8080/v1"))
    model: str = field(default_factory=lambda: os.environ.get("LLM_MODEL", "local"))
    timeout_s: float = float(os.environ.get("LLM_TIMEOUT_S", "120"))
    api_key: str = field(default_factory=lambda: os.environ.get("LLM_API_KEY", ""), repr=False)
    calls: int = 0
    variant: int = 0
    VARIANTS = ((True, False), (False, False), (False, True))   # (response_format, merge system into user)

    def _body(self, system: str, user: str, max_tokens: int, use_rf: bool, merge: bool) -> dict:
        msgs = ([{"role": "user", "content": system + "\n\n" + user}] if merge else
                [{"role": "system", "content": system}, {"role": "user", "content": user}])
        body = {"model": self.model, "messages": msgs, "temperature": 0, "max_tokens": max_tokens}
        if use_rf:
            body["response_format"] = {"type": "json_object"}
        if os.environ.get("LLM_NO_THINK") == "1":    # thinking models: answer directly (llama.cpp template switch)
            body["chat_template_kwargs"] = {"enable_thinking": False}
        if os.environ.get("LLM_MAX_TOKENS"):          # e.g. 1500 when thinking is left on
            body["max_tokens"] = int(os.environ["LLM_MAX_TOKENS"])
        return body

    def chat_json(self, system: str, user: str, max_tokens: int = 300) -> dict:
        """One chat completion that must return a JSON object. Raises ValueError if it does not."""
        url = self.base_url.rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else None
        v, transient_left = self.variant, 1
        while True:
            try:
                self.calls += 1
                resp = _post_json(url, self._body(system, user, max_tokens, *self.VARIANTS[v]), self.timeout_s, headers)
                self.variant = v
                break
            except (ToolError, TransientError) as e:
                code = getattr(e, "http_code", None)
                if code in (400, 422, 500, 501) and v + 1 < len(self.VARIANTS):
                    v += 1
                    continue
                if isinstance(e, TransientError) and transient_left:
                    transient_left -= 1
                    time.sleep(1.0)
                    continue
                if isinstance(e, ToolError):
                    raise ValueError(f"LLM request rejected: {e}") from e
                raise
        try:
            text = resp["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError, TypeError, AttributeError) as e:
            raise ValueError("malformed LLM response") from e
        return parse_json_object(THINK_RE.sub("", text))

    def ping(self) -> str | None:
        """Return None if the server answers a trivial chat call, else the error text."""
        try:
            self.chat_json("Return only JSON.", 'Reply with {"ok": true}', max_tokens=20)
            return None
        except ValueError:
            return None            # server is up; it just didn't return JSON for the probe
        except Exception as e:      # noqa: BLE001
            return str(e)


def parse_json_object(text: str) -> dict:
    """First JSON object in the text (ignores code fences and trailing chatter)."""
    start = text.find("{")
    if start < 0:
        raise ValueError(f"no JSON object in model output: {text.strip()[:120]!r}")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(obj, dict):
        raise ValueError("model output is not a JSON object")
    return obj
