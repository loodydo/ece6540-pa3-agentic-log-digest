#!/usr/bin/env python3
"""
evalkit.py - a small, honest evaluation runner for your own pipeline.

ECE-6540 AI Architecture. Evaluation session.

The idea
--------
Every case in cases.jsonl says, before you look at any output, what an
acceptable answer is. Each check is marked as one of two levels:

    shape     the output has the right form: it parsed, the fields exist, the
              exit code was 0, the file was written
    meaning   the output is actually right: the value is correct, the mesh is
              not a sliver, the patch removed the root user, the status says
              "missing" when nothing was found

The runner reports both pass rates side by side, each with a Wilson 95 percent
interval. The gap between them is the number of outputs that look fine and are
wrong. In Project 2, most of the interesting failures lived in that gap.

Usage
-----
    python evalkit.py run                       # uses eval.json in this folder
    python evalkit.py run --config my_eval.json
    python evalkit.py run --only C03,C07
    python evalkit.py agree labels_human.csv labels_judge.csv

Config (eval.json)
------------------
    {
      "command": "python demo/demo_system.py {input}",   # how to run one case
      "cases": "demo/cases.jsonl",
      "checks_module": "demo/checks.py",                  # optional custom checks
      "timeout_s": 60
    }

{input} is replaced by the case's "input" string, shell-quoted. {input_file} is
replaced by the path of a temporary file holding the case's "input" (string or
JSON), for systems that read a file. A case may instead give "output_file": the
path of an output you already produced (for GUI, notebook, or cluster systems
you cannot run from here); then nothing is run and that file is graded.

Case format (one JSON object per line)
--------------------------------------
    {"id": "C01", "tags": ["normal"],
     "criteria": "Reports 21.5 C for the cabin sensor.",      # written FIRST
     "input": "2026-10-20T10:00:00Z cabin temp=21.5C",
     "checks": [
        {"level": "shape",   "type": "exit_code", "equals": 0},
        {"level": "shape",   "type": "json_valid"},
        {"level": "meaning", "type": "json_field", "path": "value_c", "equals": 21.5, "tol": 0.05}
     ]}

Check types: exit_code, json_valid, json_field (equals, tol, in, present),
range (path, min, max), regex (pattern, on stdout), not_regex, file_exists
(path), file_size (path, min_bytes, max_bytes), python (fn: name of a function
in checks_module taking (case, result) and returning (bool, message)).

Output goes to runs/<timestamp>/: results.md (fixed table), results.csv,
manifest.json (config, case-file hash, command, Python version), and one
JSON record per case with stdout, stderr, latency and every check result.
Standard library only.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------

def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fmt_rate(k, n):
    lo, hi = wilson(k, n)
    return "%d/%d (%.0f%%, 95%% CI %.0f to %.0f%%)" % (k, n, 100 * k / n if n else 0, 100 * lo, 100 * hi)


# ----------------------------------------------------------------------------
# Running one case
# ----------------------------------------------------------------------------

def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def get_path(obj, path):
    """Dotted path into parsed JSON: 'result.items.0.name'."""
    cur = obj
    for part in path.split("."):
        if isinstance(cur, list):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError):
                raise KeyError(path)
        elif isinstance(cur, dict):
            if part not in cur:
                raise KeyError(path)
            cur = cur[part]
        else:
            raise KeyError(path)
    return cur


def run_case(case, cfg, base):
    result = {"stdout": "", "stderr": "", "exit_code": None, "latency_s": None, "json": None, "error": None}
    if "output_file" in case:
        p = os.path.join(base, case["output_file"])
        try:
            with open(p, encoding="utf-8") as f:
                result["stdout"] = f.read()
            result["exit_code"] = 0
        except OSError as e:
            result["error"] = "cannot read output_file: %s" % e
    else:
        inp = case.get("input", "")
        tmp = None
        cmd = cfg["command"]
        if "{input_file}" in cmd:
            tmp = tempfile.NamedTemporaryFile("w", suffix=".json" if not isinstance(inp, str) else ".txt",
                                              delete=False, encoding="utf-8")
            tmp.write(inp if isinstance(inp, str) else json.dumps(inp))
            tmp.close()
            cmd = cmd.replace("{input_file}", shlex.quote(tmp.name))
        if "{input}" in cmd:
            cmd = cmd.replace("{input}", shlex.quote(inp if isinstance(inp, str) else json.dumps(inp)))
        t0 = time.perf_counter()
        try:
            cp = subprocess.run(cmd, shell=True, cwd=base, capture_output=True, text=True,
                                timeout=cfg.get("timeout_s", 60))
            result.update(stdout=cp.stdout, stderr=cp.stderr[-4000:], exit_code=cp.returncode)
        except subprocess.TimeoutExpired:
            result["error"] = "timeout after %ss" % cfg.get("timeout_s", 60)
        result["latency_s"] = round(time.perf_counter() - t0, 3)
        if tmp:
            os.unlink(tmp.name)
    try:
        result["json"] = json.loads(result["stdout"])
    except (json.JSONDecodeError, TypeError):
        result["json"] = None
    return result


def apply_check(chk, case, result, base, custom):
    t = chk["type"]
    js = result["json"]
    try:
        if t == "exit_code":
            return result["exit_code"] == chk.get("equals", 0), "exit %s" % result["exit_code"]
        if t == "json_valid":
            return js is not None, "parsed" if js is not None else "stdout is not JSON"
        if t in ("json_field", "range"):
            if js is None:
                return False, "no JSON"
            try:
                v = get_path(js, chk["path"])
            except KeyError:
                return False, "missing %s" % chk["path"]
            if t == "range":
                ok = isinstance(v, (int, float)) and chk.get("min", -math.inf) <= v <= chk.get("max", math.inf)
                return ok, "%s=%r" % (chk["path"], v)
            if chk.get("present"):
                return True, "%s present" % chk["path"]
            if "in" in chk:
                return v in chk["in"], "%s=%r" % (chk["path"], v)
            if "equals" in chk:
                exp = chk["equals"]
                if isinstance(exp, (int, float)) and isinstance(v, (int, float)) and not isinstance(v, bool):
                    return abs(v - exp) <= chk.get("tol", 0), "%s=%r, expected %r" % (chk["path"], v, exp)
                return v == exp, "%s=%r, expected %r" % (chk["path"], v, exp)
            return True, "%s present" % chk["path"]
        if t == "regex":
            return re.search(chk["pattern"], result["stdout"]) is not None, "pattern %s" % chk["pattern"]
        if t == "not_regex":
            return re.search(chk["pattern"], result["stdout"]) is None, "pattern %s absent" % chk["pattern"]
        if t == "file_exists":
            return os.path.exists(os.path.join(base, chk["path"])), chk["path"]
        if t == "file_size":
            p = os.path.join(base, chk["path"])
            if not os.path.exists(p):
                return False, "missing %s" % chk["path"]
            s = os.path.getsize(p)
            return chk.get("min_bytes", 0) <= s <= chk.get("max_bytes", math.inf), "%s is %d bytes" % (chk["path"], s)
        if t == "python":
            if custom is None or not hasattr(custom, chk["fn"]):
                return False, "no custom check named %s" % chk["fn"]
            ok, msg = getattr(custom, chk["fn"])(case, result)
            return bool(ok), str(msg)
        return False, "unknown check type %s" % t
    except Exception as e:  # a broken check fails, and says why
        return False, "check raised %s: %s" % (type(e).__name__, e)


# ----------------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------------

def cmd_run(a):
    cfg_path = os.path.abspath(a.config)
    base = os.path.dirname(cfg_path)
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    cases_path = os.path.join(base, cfg["cases"])
    cases = [json.loads(l) for l in open(cases_path, encoding="utf-8") if l.strip() and not l.startswith("//")]
    if a.only:
        keep = set(a.only.split(","))
        cases = [c for c in cases if c["id"] in keep]
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        sys.exit("duplicate case ids in %s" % cases_path)
    for c in cases:
        if not c.get("criteria"):
            sys.exit("case %s has no 'criteria'. Write what acceptable means before running." % c["id"])
        if not any(ch.get("level") == "meaning" for ch in c.get("checks", [])):
            print("warning: case %s has no meaning-level check, so it can only test shape" % c["id"])

    custom = None
    if cfg.get("checks_module"):
        p = os.path.join(base, cfg["checks_module"])
        spec = importlib.util.spec_from_file_location("custom_checks", p)
        custom = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(custom)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = os.path.join(base, a.out, stamp)
    os.makedirs(os.path.join(out, "cases"))

    rows = []
    for c in cases:
        r = run_case(c, cfg, base)
        checks = []
        for chk in c.get("checks", []):
            ok, msg = apply_check(chk, c, r, base, custom)
            checks.append({"level": chk.get("level", "meaning"), "type": chk["type"], "ok": ok, "msg": msg})
        shape_ok = r["error"] is None and all(x["ok"] for x in checks if x["level"] == "shape")
        meaning_ok = shape_ok and all(x["ok"] for x in checks)
        first_fail = next((x["msg"] for x in checks if not x["ok"]), r["error"] or "")
        rows.append({"id": c["id"], "tags": ",".join(c.get("tags", [])), "shape": shape_ok,
                     "meaning": meaning_ok, "latency_s": r["latency_s"], "first_failure": first_fail,
                     "criteria": c["criteria"]})
        with open(os.path.join(out, "cases", c["id"] + ".json"), "w", encoding="utf-8") as f:
            json.dump({"case": c, "result": {k: v for k, v in r.items() if k != "json"}, "checks": checks},
                      f, indent=2)

    n = len(rows)
    ks = sum(r["shape"] for r in rows)
    km = sum(r["meaning"] for r in rows)
    lines = ["| Case | Tags | Shape | Meaning | Latency (s) | First failed check |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| %s | %s | %s | %s | %s | %s |" % (
            r["id"], r["tags"], "pass" if r["shape"] else "FAIL", "pass" if r["meaning"] else "FAIL",
            "" if r["latency_s"] is None else r["latency_s"], r["first_failure"].replace("|", "/")))
    lines += ["", "Shape pass:   " + fmt_rate(ks, n),
              "Meaning pass: " + fmt_rate(km, n),
              "Valid but wrong (shape pass, meaning fail): %d" % (ks - km)]
    tags = sorted({t for r in rows for t in r["tags"].split(",") if t})
    for t in tags:
        sub = [r for r in rows if t in r["tags"].split(",")]
        lines.append("  tag %-12s meaning pass %s" % (t + ":", fmt_rate(sum(r["meaning"] for r in sub), len(sub))))
    table = "\n".join(lines)
    print(table)
    with open(os.path.join(out, "results.md"), "w", encoding="utf-8") as f:
        f.write(table + "\n")
    with open(os.path.join(out, "results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json.dump({"timestamp_utc": stamp, "config": cfg, "config_file": cfg_path,
               "cases_file": cases_path, "cases_sha256": sha(cases_path),
               "only": a.only or None, "python": sys.version.split()[0]},
              open(os.path.join(out, "manifest.json"), "w", encoding="utf-8"), indent=2)
    print("\nWrote %s" % out)


def read_labels(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {r["id"]: r["label"].strip().lower() for r in csv.DictReader(f)}


def cmd_agree(a):
    """Compare two label files (columns: id,label), e.g. your labels against an LLM judge's."""
    A, B = read_labels(a.a), read_labels(a.b)
    ids = sorted(set(A) & set(B))
    if not ids:
        sys.exit("no case ids in common")
    n = len(ids)
    agree = sum(A[i] == B[i] for i in ids)
    cats = sorted(set(A[i] for i in ids) | set(B[i] for i in ids))
    pe = sum((sum(A[i] == c for i in ids) / n) * (sum(B[i] == c for i in ids) / n) for c in cats)
    po = agree / n
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    print("Cases compared: %d" % n)
    print("Raw agreement:  " + fmt_rate(agree, n))
    print("Cohen's kappa:  %.2f   (agreement beyond chance; 0 means chance level)" % kappa)
    print("\nConfusion (rows = %s, columns = %s)" % (os.path.basename(a.a), os.path.basename(a.b)))
    print("%-10s" % "" + "".join("%10s" % c for c in cats))
    for r in cats:
        print("%-10s" % r + "".join("%10d" % sum(A[i] == r and B[i] == c for i in ids) for c in cats))
    dis = [i for i in ids if A[i] != B[i]]
    if dis:
        print("\nDisagreements: " + ", ".join(dis))


def main():
    ap = argparse.ArgumentParser(description="Small evaluation runner: shape versus meaning")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", default=os.path.join(HERE, "eval.json"))
    r.add_argument("--only", default="")
    r.add_argument("--out", default="runs")
    g = sub.add_parser("agree")
    g.add_argument("a")
    g.add_argument("b")
    a = ap.parse_args()
    cmd_run(a) if a.cmd == "run" else cmd_agree(a)


if __name__ == "__main__":
    main()
