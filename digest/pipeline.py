"""Orchestration: Input -> Validation -> Transformation -> Representation -> Inference
-> Postprocessing -> Constraints/Policy -> Output, with a structured log record per stage.

Startup self-test [hardened, FI-3/FI-4] runs before any window is processed:
  tokenizer_pin   the budget tokenizer must split text exactly like the model's tokenizer
  runtime_compat  if the canary was qualified on a real runtime, the server must be exactly
                  that build serving that model file (configuration pinning). Without such a
                  record, a Bonsai 2 file (prism.hadamard.* metadata) needs upstream
                  llama.cpp >= b11555. PrismML's own llama.cpp numbers its builds lower
                  (prism-b10777) yet runs Bonsai 2, so only a qualification record admits it.
  canary          a stored golden window must reproduce its expected evidence and procedure
If any check fails, the LLM path is disabled and every window gets the raw excerpt.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

from .contracts import ContractViolation, require
from .infer import HADAMARD_MIN_BUILD
from .observe import Observer
from .policy import _size, finalize, gates, raw_excerpt
from .postprocess import postprocess
from .represent import BM25, represent
from .tokenizer import ServerTokenizer, load_tokenizer
from .transform import transform
from .validate import validate

DATA = Path(__file__).resolve().parent.parent / "data"


@dataclass
class Config:
    n_ctx: int = 2048            # bounds prefill time and KV memory on the flight target
    reserve: int = 256           # answer tokens: compact grammar worst case is 219
    overhead: int = 360          # system prompt + header + 3 candidates (C3 verifies)
    top_k: int = 3
    bm25_floor: float = 4.5          # between best no-match (3.2) and worst match (6.0)
    max_digest_bytes: int = 1024
    budget_tokenizer: str = "qwen35"   # vocab name, or "server" to use the served model's own
    clip_mode: str = "anchored"
    # hardening added after the failure-injection runs; as_proposed() turns it off
    c1_physical_ranges: bool = True    # FI-2
    c2_invariants: bool = True         # FI-1
    c3_tokenizer_pin: bool = True      # FI-3
    grounding_gate: bool = True        # FI-4 (per digest) and FI-1 (coverage)
    startup_selftest: bool = True      # FI-3, FI-4
    fail_safe: bool = True             # any stage error -> raw excerpt instead of a crash
    canary: str = "canary.json"        # golden window qualified for this model + runtime

    @classmethod
    def as_proposed(cls, **kw):
        return cls(c1_physical_ranges=False, c2_invariants=False, c3_tokenizer_pin=False,
                   grounding_gate=False, startup_selftest=False, fail_safe=False, **kw)


class Pipeline:
    def __init__(self, cfg: Config, backend, observer: Observer | None = None, server_url: str | None = None):
        self.cfg, self.backend = cfg, backend
        self.obs = observer or Observer()
        self.icd = json.loads((DATA / "icd_v3.json").read_text(encoding="utf-8"))
        self.index = BM25(json.loads((DATA / "procedures.json").read_text(encoding="utf-8"))["procedures"])
        self.budget_tok = (ServerTokenizer(server_url) if cfg.budget_tokenizer == "server"
                           else load_tokenizer(cfg.budget_tokenizer))
        self.llm_ok, self.selftest = True, {}
        if cfg.startup_selftest:
            self._selftest()

    # ------------------------------------------------------------------ startup
    def _selftest(self):
        meta, build = self.backend.model_meta, self.backend.runtime_build
        path = DATA / self.cfg.canary
        canary = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        pin = (canary or {}).get("runtime")
        if pin:     # qualified on the ground: exactly that runtime build and model file
            runtime_ok = (self.backend.build_info == pin["build_info"]
                          and pin.get("model_file") in (None, self.backend.model_file_name))
        else:       # no qualification record: upstream llama.cpp must be new enough
            runtime_ok = not (any(k.startswith("prism.hadamard") for k in meta) and build < HADAMARD_MIN_BUILD)
        checks = {
            "tokenizer_pin": self.budget_tok.fingerprint == self.backend.fingerprint,
            "runtime_compat": runtime_ok,
        }
        if all(checks.values()):
            if canary is None:                  # never qualified for this model: fail closed
                checks["canary"] = False
            else:
                d = self.run(canary["window"])
                checks["canary"] = (d["conf"] == "OK" and d["proc"] == canary["expect"]["procedure"]
                                    and [e["id"] for e in d["evidence"]] == canary["expect"]["evidence"])
        self.selftest = checks
        self.llm_ok = all(checks.values())
        self.obs.emit("STARTUP", "selftest", checks=checks, llm_enabled=self.llm_ok,
                      runtime_build=build, build_info=self.backend.build_info,
                      model_file=self.backend.model_file_name, canary=self.cfg.canary,
                      budget_tokenizer=self.budget_tok.fingerprint,
                      model_tokenizer=self.backend.fingerprint)

    # ------------------------------------------------------------------ per window
    def run(self, window: dict) -> dict:
        cfg, obs = self.cfg, self.obs
        win = window.get("window_id", "?") if isinstance(window, dict) else "?"
        ctx = self.last_ctx = None
        try:
            with obs.timed(win, "validate", {}) as f:
                vw = validate(window, self.icd, cfg.c1_physical_ranges)
                f.update(contract="window_v1", tlm_in=vw.stats["tlm_in"], log_in=vw.stats["log_in"],
                         tlm_dropped=vw.stats["tlm_dropped"], quarantined=vw.stats["quarantined"])
            with obs.timed(win, "transform", {}) as f:
                ctx = transform(vw, self.icd, cfg, self.budget_tok.count)
                self.last_ctx = ctx                      # evaluation hook (provenance of cited lines)
                kept = {ln.id for ln in ctx.lines}
                f.update(contract="ctx_v1", lines_total=len(ctx.all_lines), lines_kept=len(ctx.lines),
                         lines_dropped=ctx.n_dropped, trigger_kept=ctx.trigger_id in kept,
                         ctx_tokens=ctx.ctx_tokens, budget=ctx.budget,
                         viol_channels=[ln.msg.split()[0] for ln in ctx.all_lines if ln.lvl == "VIOL"])
            if not self.llm_ok:
                return self._out(win, raw_excerpt(ctx, ["LLM_DISABLED"], cfg.max_digest_bytes))
            with obs.timed(win, "represent", {}) as f:
                prompt = represent(ctx, self.index, cfg, self.budget_tok.count,
                                   self.budget_tok.fingerprint, self.backend.fingerprint)
                c = prompt.candidates
                f.update(contract="prompt_v1", tokenizer=prompt.tokenizer, prompt_tokens=prompt.prompt_tokens,
                         headroom=cfg.n_ctx - prompt.prompt_tokens - cfg.reserve, k=len(c),
                         bm25_top=prompt.retrieval_top, bm25_margin=round(c[0][1] - c[1][1], 3) if len(c) > 1 else None)
                if cfg.c3_tokenizer_pin:                 # final count with the model's own tokenizer
                    n_model = self.backend.count_prompt(prompt)
                    f["prompt_tokens_model"] = n_model
                    require(n_model + cfg.reserve <= cfg.n_ctx, "C3_CTX_MODEL", f"{n_model}+{cfg.reserve}")
            if prompt.retrieval_top < cfg.bm25_floor:    # nothing to match: skip the expensive stage
                return self._out(win, raw_excerpt(ctx, ["RETRIEVAL"], cfg.max_digest_bytes))
            with obs.timed(win, "infer", {}) as f:
                f.update(backend=self.backend.name)
                raw = self.backend.generate(prompt)
                f.update(contract="rawout_v1", out_tokens=raw.n_tokens, finish=raw.finish,
                         ms_prompt=raw.ms_prompt, ms_decode=raw.ms_decode)
            with obs.timed(win, "postprocess", {}) as f:
                draft = postprocess(raw, prompt, ctx)
                f.update(n_evidence=len(draft["evidence"]), proc=draft["proc"])
            with obs.timed(win, "policy", {}) as f:
                g = gates(draft, prompt, ctx, cfg)
                digest = finalize(draft, g, prompt, ctx, cfg)
                f.update(gates=g, conf=digest["conf"])
            return self._out(win, digest)
        except ContractViolation as e:
            return self._out(win, raw_excerpt(ctx, [e.code], cfg.max_digest_bytes,
                                              trigger=(window.get("trigger") or {}) if isinstance(window, dict) else {}))
        except Exception as e:
            if not cfg.fail_safe:
                raise                                    # Part 1 design: unhandled -> the task dies
            return self._out(win, raw_excerpt(ctx, ["STAGE_ERROR:" + type(e).__name__], cfg.max_digest_bytes,
                                              trigger=(window.get("trigger") or {}) if isinstance(window, dict) else {}))

    def _out(self, win: str, digest: dict) -> dict:
        self.obs.emit(win, "output", contract="digest_v1", conf=digest["conf"], why=digest.get("why", []),
                      bytes=_size(digest))
        return digest


def with_overrides(cfg: Config, **kw) -> Config:
    return replace(cfg, **kw)
