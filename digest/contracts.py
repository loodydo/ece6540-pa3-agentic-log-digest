"""Data contracts at the pipeline boundaries (executable).

Every boundary has a version identifier and a check. Each stage checks its own output
before handing it on; a violation raises ContractViolation(code, detail), which the
orchestrator maps to the raw-excerpt fallback (fail-safe) instead of a crash.

  C1  window_v1   Input -> Validation               raw FDIR window (JSON)
  C2  ctx_v1      Transformation -> Representation  numbered, token-budgeted context
  C3  prompt_v1   Representation -> Inference       prompt + output schema + token count
  C4  rawout_v1   Inference -> Postprocessing       raw model text
  C5  digest_v1   Policy -> Output                  digest or raw excerpt, byte-capped

Checks marked [hardened] were added after the failure-injection runs (FI-1..FI-4);
Config.as_proposed() turns them off to reproduce the Part 1 design.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

WINDOW_V, CONTEXT_V, PROMPT_V, RAWOUT_V, DIGEST_V = "window_v1", "ctx_v1", "prompt_v1", "rawout_v1", "digest_v1"

LINE_ID = re.compile(r"^L\d{3}$")
PRINTABLE = re.compile(r"^[\x20-\x7e]*$")
LEVEL_PRIORITY = {"TRIGGER": 0, "ERR": 1, "VIOL": 1, "DQ": 1, "WARN": 2, "CHG": 3, "INFO": 4}


class ContractViolation(Exception):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, detail


def require(ok: bool, code: str, detail: str = ""):
    if not ok:
        raise ContractViolation(code, detail)


# ---------------------------------------------------------------- C2 context
@dataclass
class Line:
    id: str            # L001..L999, assigned in time order before clipping (gaps = dropped lines)
    t: float           # s relative to trigger (negative = before)
    src: str           # subsystem, TLM, DQ or FDIR
    lvl: str           # TRIGGER | ERR | VIOL | DQ | WARN | CHG | INFO
    msg: str
    prov: tuple = ()   # provenance: ("trigger",) | ("log", rid, ...) | ("tlm", channel) | ("dq", channel)

    @property
    def prio(self) -> int:
        return LEVEL_PRIORITY[self.lvl]

    def render(self) -> str:
        return f"{self.id} T{self.t:+06.1f} {self.src} {self.lvl} {self.msg}"


@dataclass
class Context:
    window_id: str
    trigger: dict
    lines: list            # kept lines, time order
    all_lines: list        # every transformed line (the fallback excerpt draws from these)
    trigger_id: str
    n_dropped: int
    ctx_tokens: int        # counted with the budget tokenizer
    budget: int
    quarantined: list = field(default_factory=list)
    version: str = CONTEXT_V


def check_context(ctx: Context, hardened: bool):
    ids = [ln.id for ln in ctx.lines]
    require(all(LINE_ID.match(i) for i in ids), "C2_ID", "line id format")
    require(ids == sorted(set(ids)), "C2_ORDER", "ids must be unique and ascending")
    require(all(PRINTABLE.match(ln.render()) and len(ln.render()) <= 140 for ln in ctx.lines),
            "C2_TEXT", "lines must be printable ASCII <= 140 chars")
    require(all(-300.0 <= ln.t <= 30.0 for ln in ctx.lines), "C2_RANGE", "t outside [-300, +30] s")
    require(ctx.ctx_tokens <= ctx.budget, "C2_BUDGET", f"{ctx.ctx_tokens} > {ctx.budget} tokens")
    if hardened:  # [hardened, FI-1] the content that must survive clipping is part of the contract
        require(ctx.trigger_id in ids, "C2_TRIGGER_DROPPED", "FDIR trigger line not in context")
        kept = set(ids)
        lost = [ln.id for ln in ctx.all_lines if ln.prio <= 1 and ln.id not in kept]
        require(not lost, "C2_CRITICAL_DROPPED", f"{len(lost)} ERR/VIOL/DQ lines dropped")


# ---------------------------------------------------------------- C3 prompt
@dataclass
class Prompt:
    messages: list         # chat messages (system, user)
    text: str              # chat-template rendering used for counting
    schema: dict           # JSON schema; the runtime compiles it to a decoding grammar
    allowed_ids: list      # evidence enum = kept line ids
    candidates: list       # [(procedure_id, bm25_score, title, symptoms)]
    retrieval_top: float
    prompt_tokens: int     # counted with the budget tokenizer
    n_ctx: int
    reserve: int           # tokens reserved for the answer (grammar maximum)
    tokenizer: str         # fingerprint of the tokenizer that produced prompt_tokens
    grammar: str = ""      # GBNF the runtime decodes under (compact form of `schema`)
    lines: list = field(default_factory=list)
    version: str = PROMPT_V


def check_prompt(p: Prompt, ctx: Context, model_fingerprint: str, hardened: bool):
    require(p.prompt_tokens + p.reserve <= p.n_ctx, "C3_CTX", f"{p.prompt_tokens}+{p.reserve} > {p.n_ctx}")
    require(set(p.allowed_ids) == {ln.id for ln in ctx.lines}, "C3_IDS", "evidence enum != context ids")
    require(len(p.candidates) <= 3, "C3_K", "more than 3 candidates")
    if hardened:  # [hardened, FI-3] the count is only valid for the tokenizer the model uses
        require(p.tokenizer == model_fingerprint, "C3_TOKENIZER", f"{p.tokenizer} != model {model_fingerprint}")


def output_schema(allowed_ids: list, procedures: list) -> dict:
    """Decoding grammar for C4. Field order makes the model commit to evidence first.
    Bounded lengths give a hard ceiling on output tokens, so no max_tokens cap is set."""
    return {
        "type": "object",
        "properties": {
            "evidence": {"type": "array", "items": {"type": "string", "enum": allowed_ids},
                         "minItems": 1, "maxItems": 6},
            "procedure": {"type": "string", "enum": procedures + ["NONE"]},
            "summary": {"type": "string", "minLength": 20, "maxLength": 160},
        },
        "required": ["evidence", "procedure", "summary"],
        "additionalProperties": False,
    }


def output_grammar(allowed_ids: list, procedures: list) -> str:
    """Compact GBNF equivalent of output_schema. llama.cpp's JSON-schema grammar allows up to
    20 whitespace characters at every separator, and a degraded model used them (emulation,
    random weights); this form allows none and limits the summary to printable ASCII, so the
    answer is at most 219 tokens with the Qwen tokenizer."""
    ids = " | ".join(f'"\\"{i}\\""' for i in allowed_ids)
    procs = " | ".join(f'"\\"{p}\\""' for p in procedures + ["NONE"])
    return ('root ::= "{\\"evidence\\":[" id ("," id){0,5} "],\\"procedure\\":" proc '
            '",\\"summary\\":\\"" ch{20,160} "\\"}"\n'
            f"id ::= {ids}\n"
            f"proc ::= {procs}\n"
            r"ch ::= [ !#-\[\]-~]" "\n")


# ---------------------------------------------------------------- C4 raw output
@dataclass
class RawOutput:
    text: str
    n_tokens: int
    finish: str            # "stop" | "length"
    ms_prompt: float = 0.0
    ms_decode: float = 0.0
    version: str = RAWOUT_V


def parse_raw(raw: RawOutput, schema: dict) -> dict:
    """C4 check: the raw text must be one JSON object matching the schema."""
    require(raw.finish == "stop", "C4_TRUNCATED", "generation stopped by context limit")
    try:
        obj = json.loads(raw.text)
    except json.JSONDecodeError as e:
        raise ContractViolation("C4_JSON", str(e)) from None
    props = schema["properties"]
    require(isinstance(obj, dict) and set(obj) == set(props), "C4_KEYS", str(list(obj)))
    ev = obj["evidence"]
    require(isinstance(ev, list) and 1 <= len(ev) <= 6, "C4_EVIDENCE", "1..6 items")
    require(all(e in props["evidence"]["items"]["enum"] for e in ev), "C4_EVIDENCE", "unknown line id")
    require(obj["procedure"] in props["procedure"]["enum"], "C4_PROCEDURE", obj["procedure"])
    s = obj["summary"]
    require(isinstance(s, str) and 20 <= len(s) <= 160 and PRINTABLE.match(s), "C4_SUMMARY",
            "20..160 printable ASCII chars")
    return obj


# ---------------------------------------------------------------- C5 digest
def check_digest(d: dict, max_bytes: int):
    require(d.get("v") == DIGEST_V and d.get("conf") in ("OK", "LOW"), "C5_FORMAT", "")
    require(len(json.dumps(d, separators=(",", ":")).encode()) <= max_bytes, "C5_BYTES", f"> {max_bytes} B")
