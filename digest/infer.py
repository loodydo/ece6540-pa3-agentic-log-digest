"""Model inference stage (C3 -> C4). All backends share one interface.

  ReferenceBackend  deterministic rule-based stand-in for the LLM, used for offline
                    emulation. It reads only what the prompt contains (numbered lines and
                    candidate procedures), obeys the same output grammar, and enforces the
                    context window the way llama-server does.
  GarbageBackend    emulates FI-4: an older llama.cpp build loads a Bonsai 2 Q2_0 file
                    without error but skips the Hadamard transform the weights need, so the
                    model emits noise. Under grammar-constrained decoding the noise is still
                    schema-valid JSON.
  ServerBackend     llama-server running Bonsai 2: greedy, fixed seed, compact GBNF grammar,
                    thinking disabled. No max_tokens: the grammar bounds the output and
                    C3 reserves room for its maximum length.
"""
from __future__ import annotations

import json
import math
import struct
import time
import urllib.error
import zlib
from pathlib import Path

import numpy as np

from .contracts import RawOutput
from .represent import analyze
from .tokenizer import ServerTokenizer, _get_json, _post_json, load_tokenizer

HADAMARD_MIN_BUILD = 11555        # first upstream llama.cpp build that runs Bonsai 2 correctly


class ContextOverflow(RuntimeError):
    """Mirrors llama-server: 'request (N tokens) exceeds the available context size'."""


class Backend:
    name = "base"
    runtime_build = 0
    model_meta: dict = {}
    model_file_name: str | None = None

    @property
    def build_info(self) -> str:
        """Runtime identity as llama-server reports it ("b<build>-<commit>")."""
        return f"b{self.runtime_build}-emulated"

    @property
    def fingerprint(self) -> str:
        return self.tokenizer.fingerprint

    def count_prompt(self, prompt) -> int:
        return self.tokenizer.count(prompt.text)

    def _emit(self, prompt, out_text: str, t_start: float) -> RawOutput:
        """Apply the runtime's context rules to an answer: reject an oversize prompt, stop
        generation (finish='length') when the context fills."""
        n_prompt = self.count_prompt(prompt)
        if n_prompt >= prompt.n_ctx:
            raise ContextOverflow(f"request ({n_prompt} tokens) exceeds the available context size "
                                  f"({prompt.n_ctx} tokens)")
        ids = self.tokenizer.encode(out_text)
        room = prompt.n_ctx - n_prompt - 1
        finish = "stop"
        if len(ids) > room:
            ids, finish = ids[:room], "length"
            out_text = self.tokenizer.decode(ids)
        return RawOutput(out_text, len(ids), finish)   # emulated: no model compute time


LVL_SCORE = {"TRIGGER": 100, "ERR": 6, "VIOL": 6, "WARN": 4, "DQ": 3, "CHG": 3, "INFO": 0}


class ReferenceBackend(Backend):
    """Rule-based stand-in for the LLM: score lines, cite the best, match a procedure."""
    name = "reference"

    def __init__(self, tokenizer: str = "qwen35", runtime_build: int = 11699):
        self.tokenizer = load_tokenizer(tokenizer)
        self.runtime_build = runtime_build
        self.model_meta = {"general.name": "Ternary-Bonsai-2-2B (emulated)", "prism.hadamard.version": 1}

    @staticmethod
    def _score(ln, subsys: str) -> float:
        s = LVL_SCORE[ln.lvl]
        owner = ln.msg.split("_", 1)[0] if ln.src in ("TLM", "DQ") else ln.src
        s += 2 if owner == subsys else 0
        s += 3 * math.exp(-abs(ln.t) / 90) if ln.t <= 5 else -1     # causes precede the trigger
        return s

    def generate(self, prompt) -> RawOutput:
        t_start = time.perf_counter()
        # the prompt header always names the trigger, even if clipping dropped its line
        header = prompt.messages[1]["content"].split("\n", 1)[0]          # "FDIR <id> SEV<n> <sub>: <msg>"
        fault_id, msg = header.split(" ")[1], header.split(": ", 1)[1]
        subsys = fault_id.split("_")[0]
        trig = [ln for ln in prompt.lines if ln.lvl == "TRIGGER"]
        ranked = sorted((ln for ln in prompt.lines if ln.lvl != "TRIGGER"),
                        key=lambda ln: -self._score(ln, subsys))
        cited = [ln for ln in ranked if self._score(ln, subsys) >= 4][:5]
        if not trig and not cited:                      # grammar requires at least one id
            cited = ranked[:1]
        evidence = sorted(trig + cited, key=lambda ln: ln.id)

        ev_terms = set(analyze(" ".join(f"{ln.src} {ln.msg}" for ln in evidence)))
        cand = {pid: set(analyze(f"{title} {sym}")) for pid, _, title, sym in prompt.candidates}
        common = set.intersection(*cand.values()) if len(cand) > 1 else set()
        proc, best = "NONE", 1                                  # need >= 2 distinguishing terms
        for pid, _, _, _ in prompt.candidates:
            n = len((cand[pid] - common) & ev_terms)
            if n > best:
                proc, best = pid, n

        summary = f"{fault_id} {msg}"
        logs = [ln for ln in cited if ln.src not in ("TLM", "DQ")]     # log text carries the cause
        cause = (logs or cited or [None])[0]
        if cause:
            summary += f": {cause.src} {cause.msg}"
        if len(summary) > 160:
            summary = summary[:160].rsplit(" ", 1)[0]
        summary = summary.replace('"', "'").replace("\\", "/")
        out = json.dumps({"evidence": [ln.id for ln in evidence], "procedure": proc, "summary": summary},
                         separators=(",", ":"))
        return self._emit(prompt, out, t_start)


class GarbageBackend(ReferenceBackend):
    """FI-4: weights in a rotated basis read by a runtime without the Hadamard transform."""
    name = "garbage"

    def __init__(self, tokenizer: str = "qwen35", runtime_build: int = 11400):
        super().__init__(tokenizer, runtime_build)

    def generate(self, prompt) -> RawOutput:
        t_start = time.perf_counter()
        rng = np.random.default_rng(zlib.crc32(prompt.text.encode()))
        ids = prompt.schema["properties"]["evidence"]["items"]["enum"]
        procs = prompt.schema["properties"]["procedure"]["enum"]
        ev = sorted(set(rng.choice(ids, size=int(rng.integers(1, 7)))))
        pieces = []
        while len("".join(pieces)) < 40:
            piece = self.tokenizer.decode([int(rng.integers(300, 150_000))])
            if piece.isascii() and piece.isprintable() and '"' not in piece and "\\" not in piece:
                pieces.append(piece)
        summary = "".join(pieces)[:160].strip().ljust(20, ".")
        out = json.dumps({"evidence": ev, "procedure": str(rng.choice(procs)), "summary": summary},
                         separators=(",", ":"))
        return self._emit(prompt, out, t_start)


def gguf_keys(path) -> list[str]:
    """Metadata key names from a GGUF header. Reads only the key-value section, so it works
    for tensor types the gguf Python package does not know yet (such as Q2_0)."""
    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with open(path, "rb") as f:
        def read(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))

        def string():
            return f.read(read("Q")[0]).decode("utf-8", "replace")

        def skip(t):
            if t in size:
                f.seek(size[t], 1)
            elif t == 8:
                string()
            elif t == 9:
                et, n = read("IQ")
                if et in size:
                    f.seek(size[et] * n, 1)
                else:
                    for _ in range(n):
                        skip(et)
            else:
                raise ValueError(f"unknown GGUF value type {t}")

        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        _, _, n_kv = read("IQQ")
        keys = []
        for _ in range(n_kv):
            keys.append(string())
            skip(read("I")[0])
        return keys


def gguf_meta(path) -> dict:
    """The prism.* keys of the served GGUF file. If the file cannot be read from here, the
    keys are assumed present, so the runtime-version check fails closed instead of open."""
    try:
        return {k: True for k in gguf_keys(path) if k.startswith("prism.")}
    except Exception:
        return {"prism.hadamard.unverified": True}


class ServerBackend(Backend):
    """llama-server (OpenAI-compatible) serving a Bonsai 2 GGUF."""
    name = "llama-server"

    def __init__(self, url: str, model_meta: dict | None = None, seed: int = 0,
                 model_file: str | None = None):
        self.url = url.rstrip("/")
        props = _get_json(self.url + "/props")
        self._build_info = str(props.get("build_info", "b0"))
        build = self._build_info.lstrip("b").split("-")[0]
        self.runtime_build = int(build) if build.isdigit() else 0
        self.model_file_name = Path(model_file or props.get("model_path", "") or "?").name
        self.model_meta = model_meta if model_meta is not None else \
            gguf_meta(model_file or props.get("model_path", ""))
        self.tokenizer = ServerTokenizer(self.url)
        self.seed = seed

    @property
    def build_info(self) -> str:
        return self._build_info

    def count_prompt(self, prompt) -> int:
        tmpl = _post_json(self.url + "/apply-template", {
            "messages": prompt.messages, "chat_template_kwargs": {"enable_thinking": False}})
        return self.tokenizer.count(tmpl["prompt"])

    def generate(self, prompt) -> RawOutput:
        payload = {
            "messages": prompt.messages,
            "temperature": 0.0, "seed": self.seed,              # greedy and reproducible
            "grammar": prompt.grammar,                          # compact form of prompt.schema
            "chat_template_kwargs": {"enable_thinking": False},
            "cache_prompt": False,
        }
        try:
            out = _post_json(self.url + "/v1/chat/completions", payload)
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            if "context size" in body:
                raise ContextOverflow(body) from None
            raise
        choice = out["choices"][0]
        timings, usage = out.get("timings", {}), out.get("usage", {})
        return RawOutput(choice["message"]["content"], int(usage.get("completion_tokens", 0)),
                         "length" if choice.get("finish_reason") == "length" else "stop",
                         float(timings.get("prompt_ms", 0.0)), float(timings.get("predicted_ms", 0.0)))
