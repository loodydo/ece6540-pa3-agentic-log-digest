"""Model calls for the two-agent path (Part 3).

  chat()         one chat call on llama-server's /v1/chat/completions. It sends the messages, a
                 seed, the runaway stop (max_tokens) and a json_schema response format, so the
                 model thinks first and its answer is then held to the schema. It sends no
                 sampling field and no chat_template_kwargs: the server's defaults (PrismML's
                 card values) and thinking apply. cache_prompt is false so an answer never
                 depends on what the slot held before.
  canary_call()  the one greedy call, used only by the startup integrity check: Part 2's
                 request (temperature 0, seed 0, grammar, thinking off, cache_prompt false) with
                 presence and frequency penalty 0 and repeat penalty 1.0, so a server started
                 with other sampling defaults gives the same answer.

A model for the agents is any object with .name and
    .chat(role, messages, schema, seed, max_tokens, timeout) -> Reply
ServerModel is llama-server; digest/agents.py has the rule-based stand-in; tests use scripted ones.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .contracts import RawOutput
from .tokenizer import _post_json


@dataclass
class Reply:
    content: str                    # the answer text
    reasoning: str = ""             # thinking text: trace only, never handed on
    tokens: int = 0                 # tokens generated, thinking included
    finish: str = "stop"            # "stop" | "length" | "tool_calls"
    ms_prompt: float = 0.0
    ms_decode: float = 0.0
    tool_calls: list = field(default_factory=list)      # native tool calls parsed by the server


def chat(url: str, messages: list, schema: dict, seed: int, max_tokens: int, timeout: float) -> Reply:
    payload = {
        "messages": messages,
        "seed": seed,
        "max_tokens": max_tokens,                       # runaway stop, not a budget
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "answer", "strict": True, "schema": schema}},
        "cache_prompt": False,
    }
    out = _post_json(url.rstrip("/") + "/v1/chat/completions", payload, timeout)
    choice = out["choices"][0]
    msg, timings, usage = choice["message"], out.get("timings", {}), out.get("usage", {})
    return Reply(msg.get("content") or "", msg.get("reasoning_content") or "",
                 int(usage.get("completion_tokens", 0)), str(choice.get("finish_reason") or "stop"),
                 float(timings.get("prompt_ms", 0.0)), float(timings.get("predicted_ms", 0.0)),
                 list(msg.get("tool_calls") or []))


class ServerModel:
    """llama-server (OpenAI-compatible) as the agents' model."""
    name = "llama-server"

    def __init__(self, url: str):
        self.url = url.rstrip("/")

    def chat(self, role: str, messages: list, schema: dict, seed: int, max_tokens: int, timeout: float) -> Reply:
        return chat(self.url, messages, schema, seed, max_tokens, timeout)

    def count(self, messages: list) -> int:
        """Prompt tokens as the server will see them: its chat template (thinking on), its tokenizer."""
        tmpl = _post_json(self.url + "/apply-template", {"messages": messages})
        return len(_post_json(self.url + "/tokenize", {"content": tmpl["prompt"], "add_special": False,
                                                       "parse_special": True})["tokens"])


def canary_call(backend, prompt) -> RawOutput:
    """The Part 2 single call, greedy. Stand-in backends are deterministic and are called as they are."""
    url = getattr(backend, "url", None)
    if url is None:
        return backend.generate(prompt)
    payload = {
        "messages": prompt.messages,
        "temperature": 0.0, "seed": 0,
        "presence_penalty": 0.0, "frequency_penalty": 0.0, "repeat_penalty": 1.0,
        "grammar": prompt.grammar,
        "chat_template_kwargs": {"enable_thinking": False},
        "cache_prompt": False,
    }
    out = _post_json(url + "/v1/chat/completions", payload)
    choice = out["choices"][0]
    timings, usage = out.get("timings", {}), out.get("usage", {})
    return RawOutput(choice["message"]["content"], int(usage.get("completion_tokens", 0)),
                     "length" if choice.get("finish_reason") == "length" else "stop",
                     float(timings.get("prompt_ms", 0.0)), float(timings.get("predicted_ms", 0.0)))
