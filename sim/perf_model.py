"""Latency projection for one digest on the Versal Arm cores (CPU only, Section 6).

compute rate  = cores x GHz x (64 MACs / cycles per 64-weight block) x parallel eff x matmul share
                cycles per block: llvm-mca on the compiled Q2_0 kernel (results/kernel_study.json),
                range = [simulated, resource bound]; the method underpredicts x86 by ~18% (conservative)
prefill       = prompt tokens x MACs per token / compute rate
decode/token  = max(MACs per token / compute rate, model bytes / (peak bandwidth x 0.6)) + grammar
grammar       = measured 20.7 ms/token on x86 for a 152k vocabulary, scaled by single-thread speed
tokens        = p90 of the 60-window emulation (results/summary.json)
"""
import json
import statistics as st
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "results"

PLATFORMS = {
    # cores, GHz, parallel efficiency, peak GB/s, grammar slowdown vs x86, mca key
    "Gen 1 / XQR (2x A72 @ 1.4 GHz, DDR4-3200 x64)": (2, 1.4, 0.87, 25.6, 4.5, "armv8-a cortex-a72"),
    "VEK385 (8x A78AE @ 2.2 GHz, LPDDR5X-8533 x160)": (8, 2.2, 0.75, 170.7, 1.8,
                                                       "armv8.2-a+dotprod neoverse-n1 (A76/A78 class)"),
}
MODELS = {  # Q2_0 file GB (PrismML), MACs per token (~ parameters)
    "Bonsai 2 2B": (0.55, 1.9e9), "Bonsai 2 4B": (1.21, 4.2e9),
    "Bonsai 2 9B": (2.56, 8.9e9), "Bonsai 2 27B": (7.63, 27.8e9),
}
MATMUL_SHARE, BW_EFF, GRAMMAR_X86_S = 0.9, 0.6, 0.0207


def p90(xs):
    xs = sorted(xs)
    return xs[int(round(0.9 * (len(xs) - 1)))]


def project():
    mca = json.loads((R / "kernel_study.json").read_text(encoding="utf-8"))["mca"]
    clean = next(s for s in json.loads((R / "summary.json").read_text(encoding="utf-8"))["summaries"]
                 if s["condition"] == "none__hardened")
    n_in, n_out = p90(clean["prompt_tokens_model"]), p90(clean["out_tokens"])
    rows = []
    for plat, (cores, ghz, eff, bw, gslow, key) in PLATFORMS.items():
        cyc = mca[key]
        for model, (gb, macs) in MODELS.items():
            out = {"platform": plat, "model": model, "prompt_tokens": n_in, "output_tokens": n_out}
            for tag, c in (("slow", cyc["cycles_per_block_simulated"]), ("fast", cyc["cycles_per_block_resource_bound"])):
                rate = cores * ghz * 1e9 * (64 / c) * eff * MATMUL_SHARE
                prefill = n_in * macs / rate
                dec = max(macs / rate, gb * 1e9 / (bw * 1e9 * BW_EFF)) + GRAMMAR_X86_S * gslow
                out[tag] = {"prefill_s": round(prefill, 1), "decode_s_per_token": round(dec, 3),
                            "total_s": round(prefill + n_out * dec, 1),
                            "decode_bound": "compute" if macs / rate > gb / (bw * BW_EFF) else "memory"}
            rows.append(out)
    return rows


def fmt_s(lo, hi):
    f = lambda s: f"{s / 60:.0f} min" if s >= 120 else f"{s:.0f} s"
    if lo >= 7200:
        return f"{lo / 3600:.1f} to {hi / 3600:.1f} h"
    return f"{f(lo)} to {f(hi)}"


if __name__ == "__main__":
    rows = project()
    (R / "projection.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("| Platform | Model | Prefill | Decode | Per digest | Decode bound |\n|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['platform']} | {r['model']} | {fmt_s(r['fast']['prefill_s'], r['slow']['prefill_s'])} "
              f"| {fmt_s(r['fast']['decode_s_per_token'] * r['output_tokens'], r['slow']['decode_s_per_token'] * r['output_tokens'])} "
              f"| {fmt_s(r['fast']['total_s'], r['slow']['total_s'])} | {r['slow']['decode_bound']} |")
    print(f"tokens in/out (p90): {rows[0]['prompt_tokens']}/{rows[0]['output_tokens']}")
