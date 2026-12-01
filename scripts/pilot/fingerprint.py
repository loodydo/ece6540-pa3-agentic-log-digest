"""Fingerprint of the development windows and their kept lines (suite 0..59 and the canary, 1000).

Lets two copies of the repository confirm they generate the same windows and keep the same
lines.  No model: the rule-based backend is only there so Pipeline loads the ICD and the budget
tokenizer.  With --server URL the lines are also clipped with that server's own tokenizer, which
is how the pilot builds its contexts, and the two results are compared.

    python scripts/pilot/fingerprint.py [--server http://127.0.0.1:8080]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import hashlib, json, numpy  # noqa: E401,E402
from digest.pipeline import Config, Pipeline  # noqa: E402
from digest.infer import ReferenceBackend  # noqa: E402
from digest.transform import transform  # noqa: E402
from digest.validate import validate  # noqa: E402
from sim.scenarios import make_window  # noqa: E402

cfg = Config(startup_selftest=False)
pipe = Pipeline(cfg, ReferenceBackend())
print("numpy", numpy.__version__)
allh = hashlib.sha256()
kept = {}
for i in list(range(60)) + [1000]:
    w, t = make_window(i)
    blob = json.dumps(w, separators=(",", ":")).encode()
    ctx = transform(validate(w, pipe.icd, True), pipe.icd, cfg, pipe.budget_tok.count)
    lines = "\n".join(ln.render() for ln in ctx.lines).encode()
    allh.update(hashlib.sha256(blob).digest()); allh.update(hashlib.sha256(lines).digest())  # noqa: E702
    kept[i] = lines
    if i in (0, 17, 59, 1000):
        print(i, hashlib.sha256(blob).hexdigest()[:12], hashlib.sha256(lines).hexdigest()[:12], len(ctx.lines))
print("all", allh.hexdigest()[:16])

if "--server" in sys.argv:                 # the pilot counts tokens with the served model's tokenizer
    from digest.tokenizer import ServerTokenizer
    kept_ids = {}
    for i in list(range(60)) + [1000]:
        w, t = make_window(i)
        ctx = transform(validate(w, pipe.icd, True), pipe.icd, cfg, pipe.budget_tok.count)
        kept_ids[i] = [ln.id for ln in ctx.lines]
    for url in sys.argv[sys.argv.index("--server") + 1:]:
        url = url.rstrip("/")
        tok = ServerTokenizer(url)
        print(f"\n{url}: tokenizer fingerprint vocab {pipe.budget_tok.fingerprint} | server {tok.fingerprint} | equal:",
              pipe.budget_tok.fingerprint == tok.fingerprint)
        allh, differ = hashlib.sha256(), 0
        for i in list(range(60)) + [1000]:
            w, t = make_window(i)
            blob = json.dumps(w, separators=(",", ":")).encode()
            ctx = transform(validate(w, pipe.icd, True), pipe.icd, cfg, tok.count)
            lines = "\n".join(ln.render() for ln in ctx.lines).encode()
            allh.update(hashlib.sha256(blob).digest()); allh.update(hashlib.sha256(lines).digest())  # noqa: E702
            ids = [ln.id for ln in ctx.lines]
            if ids != kept_ids[i]:
                differ += 1
                print(f"  window {i}: vocab keeps {len(kept_ids[i])} of {len(ctx.all_lines)}, server keeps {len(ids)} "
                      f"({hashlib.sha256(lines).hexdigest()[:12]}); only vocab: {sorted(set(kept_ids[i]) - set(ids))}; "
                      f"only server: {sorted(set(ids) - set(kept_ids[i]))}")
        print(f"  windows whose kept lines differ: {differ} of 61; all {allh.hexdigest()[:16]}")
