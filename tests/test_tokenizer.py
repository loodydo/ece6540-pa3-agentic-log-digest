"""The emulation tokenizer must match llama.cpp exactly on llama.cpp's own test vectors."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from digest.tokenizer import VOCAB_DIR, VocabTokenizer  # noqa: E402

SEP = "\n__ggml_vocab_test__\n"


def _cases(name):
    inp = (VOCAB_DIR / f"ggml-vocab-{name}.gguf.inp").read_text(encoding="utf-8").split(SEP)
    out = (VOCAB_DIR / f"ggml-vocab-{name}.gguf.out").read_text(encoding="utf-8").split("\n")
    inp[-1] = inp[-1].rstrip("\n").removesuffix("__ggml_vocab_test__").rstrip("\n") if inp[-1].endswith("__ggml_vocab_test__\n") else inp[-1]
    return list(zip(inp, out))


def check(name):
    tk = VocabTokenizer(name)
    bad = []
    for text, expected in _cases(name):
        exp = [int(x) for x in expected.split()]
        got = tk.encode(text)
        if got != exp:
            bad.append((text, exp, got))
    return tk, bad


def test_qwen35():
    _, bad = check("qwen35")
    assert not bad, bad[:3]


def test_qwen2():
    _, bad = check("qwen2")
    assert not bad, bad[:3]


def test_llama_bpe():
    _, bad = check("llama-bpe")
    assert not bad, bad[:3]


if __name__ == "__main__":
    for n in ("qwen35", "qwen2", "llama-bpe"):
        tk, bad = check(n)
        print(f"{n:10s} fingerprint={tk.fingerprint} cases={len(_cases(n))} mismatches={len(bad)}")
        for text, exp, got in bad[:5]:
            print("   ", repr(text[:60]), "\n      exp", exp[:20], "\n      got", got[:20])
