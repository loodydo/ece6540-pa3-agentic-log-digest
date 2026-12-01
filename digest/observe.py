"""Logging/observability: one structured record per stage per window (JSONL).

Every record carries the window id, the stage, its wall time, and the statistics the
observability plan monitors (drop counts, token headroom, retrieval score, gate results).
"""
from __future__ import annotations

import json
import time
from contextlib import contextmanager


class Observer:
    def __init__(self, path=None):
        self.records = []
        self.extra = {}             # fields added to every record (agent mode: the run's seed)
        self._f = open(path, "w", encoding="utf-8") if path else None

    def emit(self, win: str, stage: str, **fields):
        rec = {"win": win, "stage": stage, **self.extra, **fields}
        self.records.append(rec)
        if self._f:
            self._f.write(json.dumps(rec, default=str) + "\n")

    @contextmanager
    def timed(self, win: str, stage: str, fields: dict):
        """Usage: with obs.timed(win, "validate", f) as f: ...; f[...] = stat."""
        t0 = time.perf_counter()
        try:
            yield fields
        except Exception as e:
            fields["error"] = getattr(e, "code", type(e).__name__)
            raise
        finally:
            self.emit(win, stage, ms=round((time.perf_counter() - t0) * 1e3, 3), **fields)

    def close(self):
        if self._f:
            self._f.close()
