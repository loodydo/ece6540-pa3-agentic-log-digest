"""Representation stage: context -> retrieval candidates + prompt + output schema (C3).

Retrieval is BM25 over the frozen procedure corpus. The corpus is small and keyed by
fault codes and channel mnemonics, which lexical matching handles exactly and a dense
embedder handles poorly; it also removes a second model from the flight software.
The final prompt is counted with the budget tokenizer and checked against n_ctx.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from .contracts import Prompt, check_prompt, output_grammar, output_schema

STOP = {"or", "and", "the", "a", "an", "to", "of", "from", "while", "with", "on", "in", "at", "after",
        "before", "for", "by", "is", "are", "below", "above", "high", "low", "near", "another", "than"}

SYSTEM = (
    "You curate onboard spacecraft fault logs for ground operators. Use only the numbered lines given. "
    "Return JSON with: evidence (1 to 6 line ids that best explain the event, including the FDIR trigger "
    "line), procedure (the candidate whose symptoms match the evidence, or NONE if none matches), and "
    "summary (at most 160 characters: what happened and the likely cause, quoting names and values "
    "exactly as they appear in the cited lines). Do not recommend actions."
)


def analyze(text: str) -> list:
    return [w for w in re.findall(r"[a-z0-9_]+", text.lower()) if len(w) > 1 and w not in STOP]


class BM25:
    def __init__(self, procedures: list, k1: float = 1.2, b: float = 0.75):
        self.procs = procedures
        self.docs = [Counter(analyze(p["title"] + " " + p["symptoms"]) +
                             [f.lower() for f in p["fault_ids"]] * 3) for p in procedures]
        self.k1, self.b = k1, b
        self.avgdl = sum(sum(d.values()) for d in self.docs) / len(self.docs)
        n = len(self.docs)
        df = Counter(t for d in self.docs for t in d)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def search(self, terms: set, k: int) -> list:
        scores = []
        for p, d in zip(self.procs, self.docs):
            dl = sum(d.values())
            s = sum(self.idf[t] * d[t] * (self.k1 + 1) / (d[t] + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
                    for t in terms if t in d)
            if s > 0:
                scores.append((s, p))
        scores.sort(key=lambda x: -x[0])
        return [(p["id"], round(s, 3), p["title"], p["symptoms"]) for s, p in scores[:k]]


def query_terms(ctx) -> set:
    trig = ctx.trigger
    terms = set(analyze(f"{trig['fault_id']} {trig['subsystem']} {trig['msg']}"))
    for ln in ctx.lines:
        if ln.lvl not in ("INFO", "TRIGGER"):
            terms |= set(analyze(f"{ln.src} {ln.msg}"))
    return terms


def render_chat(system: str, user: str) -> str:
    """Qwen3.5 chat template with enable_thinking=false (models/templates/Qwen3.5-4B.jinja)."""
    return (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def represent(ctx, index: BM25, cfg, count, fingerprint: str, model_fingerprint: str) -> Prompt:
    trig = ctx.trigger
    cands = index.search(query_terms(ctx), cfg.top_k)
    top = cands[0][1] if cands else 0.0
    body = "\n".join(ln.render() for ln in ctx.lines)
    proc_text = "\n".join(f"{pid}: {title}. Symptoms: {sym}" for pid, _, title, sym in cands)
    user = (f"FDIR {trig['fault_id']} SEV{trig['severity']} {trig['subsystem']}: {trig['msg']}\n"
            f"EVENT WINDOW (T = seconds from trigger; {ctx.n_dropped} lower-priority lines omitted):\n{body}\n"
            f"CANDIDATE PROCEDURES:\n{proc_text}\nNONE: no candidate matches the evidence.")
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    text = render_chat(SYSTEM, user)
    prompt = Prompt(messages=messages, text=text,
                    schema=output_schema([ln.id for ln in ctx.lines], [c[0] for c in cands]),
                    allowed_ids=[ln.id for ln in ctx.lines], candidates=cands, retrieval_top=top,
                    prompt_tokens=count(text), n_ctx=cfg.n_ctx, reserve=cfg.reserve,
                    tokenizer=fingerprint, lines=list(ctx.lines),
                    grammar=output_grammar([ln.id for ln in ctx.lines], [c[0] for c in cands]))
    check_prompt(prompt, ctx, model_fingerprint, hardened=cfg.c3_tokenizer_pin)
    return prompt
