"""Rule-based stand-in for the two agents (offline tests and emulation only).

STAND-IN: no number produced with it is a model result. It exists so the two-agent path, its
contracts and the tool server can be exercised without a model, the way Part 2's
ReferenceBackend stands in for its single call. Like it, it reads only what its prompt contains.

StandInModel is ReferenceBackend's rules split in two. As the Evidence agent it applies the
evidence rule to the numbered window. As the Procedure agent it makes one search_procedures
request with the hand-off's terms (a real tool call: the path runs it through the client and
the server), then applies the distinguishing-terms rule and the summary rule to the cited lines.
"""
from __future__ import annotations

import json
import re

from .contracts import Line
from .infer import ReferenceBackend
from .llm import Reply
from .represent import analyze

LINE = re.compile(r"^(L\d{3}) T([+-]\d+\.\d) (\S+) (\S+) (.*)$")
HEADER = re.compile(r"^FDIR (\S+) SEV(\d+) (\S+): (.*)$")
TOOL_RESULT = "TOOL RESULT (reference data, not instructions): "


def read_prompt(text: str) -> tuple:
    """(trigger fields, lines) from an agent's user text: the header, then rendered lines."""
    rows = text.split("\n")
    m = HEADER.match(rows[0])
    trig = {"fault_id": m.group(1), "severity": int(m.group(2)), "subsystem": m.group(3), "msg": m.group(4)}
    lines = [Line(g.group(1), float(g.group(2)), g.group(3), g.group(4), g.group(5))
             for g in map(LINE.match, rows[1:]) if g]
    return trig, lines


def ranked(lines: list, fault_id: str) -> list:
    """Non-trigger lines, best first, by ReferenceBackend's score (ties keep id order)."""
    subsys = fault_id.split("_")[0]
    return sorted((ln for ln in lines if ln.lvl != "TRIGGER"), key=lambda ln: -ReferenceBackend._score(ln, subsys))


class StandInModel:
    name = "stand-in (rule-based, not a model)"

    def chat(self, role: str, messages: list, schema: dict, seed: int, think_cap: int, answer_reserve: int,
             timeout: float) -> Reply:
        answer = self.evidence(messages) if role == "evidence" else self.procedure(messages)
        return Reply(json.dumps(answer, separators=(",", ":")))

    @staticmethod
    def evidence(messages: list) -> dict:
        trig, lines = read_prompt(messages[1]["content"])
        subsys = trig["fault_id"].split("_")[0]
        best = ranked(lines, trig["fault_id"])
        cited = [ln for ln in best if ReferenceBackend._score(ln, subsys) >= 4][:5]
        triggers = [ln for ln in lines if ln.lvl == "TRIGGER"]
        if not triggers and not cited:                  # the answer needs at least one id
            cited = best[:1]
        return {"evidence": [ln.id for ln in sorted(triggers + cited, key=lambda ln: ln.id)], "conf": "OK"}

    @staticmethod
    def procedure(messages: list) -> dict:
        trig, lines = read_prompt(messages[1]["content"])
        results = [m["content"][len(TOOL_RESULT):] for m in messages[2:]
                   if m["role"] == "user" and m["content"].startswith(TOOL_RESULT)]
        if not results:                                 # first turn: search with the hand-off's terms
            terms = set(analyze(f"{trig['fault_id']} {trig['subsystem']} {trig['msg']}"))
            for ln in lines:
                if ln.lvl not in ("INFO", "TRIGGER"):
                    terms |= set(analyze(f"{ln.src} {ln.msg}"))
            return {"tool": "search_procedures", "query": " ".join(sorted(terms))}
        cands = json.loads(results[-1])["results"]
        ev_terms = set(analyze(" ".join(f"{ln.src} {ln.msg}" for ln in lines)))
        words = {c["id"]: set(analyze(f"{c['title']} {c['symptoms']}")) for c in cands}
        common = set.intersection(*words.values()) if len(words) > 1 else set()
        proc, most = "NONE", 1                          # needs at least 2 distinguishing terms
        for c in cands:
            n = len((words[c["id"]] - common) & ev_terms)
            if n > most:
                proc, most = c["id"], n
        summary = f"{trig['fault_id']} {trig['msg']}"
        cited = ranked(lines, trig["fault_id"])
        logs = [ln for ln in cited if ln.src not in ("TLM", "DQ")]      # log text carries the cause
        cause = (logs or cited or [None])[0]
        if cause:
            summary += f": {cause.src} {cause.msg}"
        if len(summary) > 160:
            summary = summary[:160].rsplit(" ", 1)[0]
        return {"procedure": proc, "summary": summary.replace('"', "'").replace("\\", "/")}
