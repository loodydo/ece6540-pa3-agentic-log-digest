"""Model card data for a served model, as JSON, taken from the running llama-server.

    python scripts/model_card.py --server http://127.0.0.1:8080 --model-file M.gguf --out results/model_card_27b.json \
        [--runs results/agents/27b_smoke/none__after/runs.jsonl]

Records: the GGUF file (name, bytes, SHA-256), its metadata (name, size label, file type and the
other scalar keys), the context length and the sampling defaults the server reports (/props),
the llama.cpp build, the server's full command line (the home folder is written as
%USERPROFILE%), and, if --runs names a run_agents_suite.py record file, the measured tokens per
second for prompt and generation on the Evidence agent's calls. Reads only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics as st
import struct
import subprocess
import sys
import urllib.request
from pathlib import Path

SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def gguf_metadata(path: str) -> dict:
    """Scalar and string key-values of a GGUF header (arrays are noted by length only)."""
    out = {}
    with open(path, "rb") as f:
        def read(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))

        def string():
            return f.read(read("Q")[0]).decode("utf-8", "replace")

        def value(t):
            if t in SCALAR:
                return read(SCALAR[t])[0]
            if t == 8:
                return string()
            if t == 9:
                et, n = read("IQ")
                for _ in range(n):
                    value(et)
                return f"<array of {n}>"
            raise ValueError(f"unknown GGUF value type {t}")

        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        version, n_tensors, n_kv = read("IQQ")
        out["gguf.version"], out["gguf.tensor_count"] = version, n_tensors
        for _ in range(n_kv):
            key = string()
            v = value(read("I")[0])
            out[key] = (v[:200] + f"... <{len(v)} chars>") if isinstance(v, str) and len(v) > 400 else v
    return out


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 22), b""):
            h.update(part)
    return h.hexdigest()


def get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read())


def server_command_line(port: str) -> str | None:
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "Get-CimInstance Win32_Process -Filter \"Name='llama-server.exe'\" | ForEach-Object { $_.CommandLine }"],
                         capture_output=True, text=True).stdout
    for line in out.splitlines():
        if f"--port {port}" in line:
            return line.strip().replace(str(Path.home()), "%USERPROFILE%")
    return None


def speeds(runs: Path) -> dict:
    prompt, gen = [], []
    for line in runs.read_text(encoding="utf-8").splitlines():
        stage = {t["stage"]: t for t in json.loads(line).get("trace", [])}
        ev, rp = stage.get("evidence"), stage.get("represent")
        if ev and rp and ev.get("ms_prompt") and ev.get("ms_decode"):
            prompt.append(rp["prompt_tokens"] / (ev["ms_prompt"] / 1e3))
            gen.append(ev["tokens"] / (ev["ms_decode"] / 1e3))
    if not gen:
        return {}
    return {"source": runs.as_posix(), "calls": len(gen), "what": "Evidence agent calls, model alone on the GPU",
            "prompt_tokens_per_s": {"median": round(st.median(prompt)), "min": round(min(prompt)), "max": round(max(prompt))},
            "generation_tokens_per_s": {"median": round(st.median(gen), 1), "min": round(min(gen), 1),
                                        "max": round(max(gen), 1)}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--server", required=True)
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--runs", type=Path, help="run_agents_suite.py records to measure tokens per second from")
    a = ap.parse_args()
    url = a.server.rstrip("/")
    props = get(url + "/props")
    dgs = props.get("default_generation_settings") or {}
    params = dgs.get("params") or {}
    meta = gguf_metadata(a.model_file)
    arch = meta.get("general.architecture", "")
    card = {
        "gguf": {"file": Path(a.model_file).name, "bytes": Path(a.model_file).stat().st_size,
                 "sha256": sha256(a.model_file)},
        "name": meta.get("general.name"), "size_label": meta.get("general.size_label"),
        "file_type": meta.get("general.file_type"), "quantization_version": meta.get("general.quantization_version"),
        "architecture": arch, "context_length_trained": meta.get(f"{arch}.context_length"),
        "server": {"build_info": props.get("build_info"), "n_ctx": dgs.get("n_ctx"), "total_slots": props.get("total_slots"),
                   "model_alias": props.get("model_alias"), "command_line": server_command_line(url.rsplit(":", 1)[-1]),
                   "sampling_defaults": {k: params.get(k) for k in (
                       "temperature", "top_k", "top_p", "min_p", "presence_penalty", "frequency_penalty", "repeat_penalty",
                       "repeat_last_n", "seed", "n_predict") if k in params}},
        "measured": speeds(a.runs) if a.runs and a.runs.exists() else {},
        "gguf_metadata": meta,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(card, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in card.items() if k != "gguf_metadata"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
