"""Token counting for the context budget.

The budget must be computed with the *model's* tokenizer. Two implementations share
one interface (.count(text), .fingerprint):

  VocabTokenizer   byte-level BPE rebuilt from a llama.cpp vocab GGUF. Used for offline
                   emulation; validated against llama.cpp's own tokenizer test vectors
                   (tests/test_tokenizer.py).
  ServerTokenizer  asks the running llama-server (/tokenize), i.e. the exact tokenizer
                   embedded in the model file being served.

The fingerprint identifies vocabulary + pre-tokenizer. Contract C3 pins it, so a budget
computed with one tokenizer can never be sent to a model that uses another (FI-3).
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
from functools import lru_cache
from pathlib import Path

# Pre-tokenizer regexes, copied from llama.cpp src/llama-vocab.cpp (case-insensitive
# contractions expanded the same way llama.cpp does).
_CONTRACTIONS = "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
PRE_TOKENIZER_REGEX = {
    # Qwen family: every digit is its own pre-token
    "qwen2": _CONTRACTIONS + r"|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    "qwen35": _CONTRACTIONS + r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    # Llama 3: digits grouped up to three
    "llama-bpe": _CONTRACTIONS + r"|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
}

VOCAB_DIR = Path(__file__).resolve().parent.parent / "data" / "vocab"

# Fingerprint = hash of the token ids for a probe string that exercises digits, mnemonics,
# hex, punctuation, combining marks and a chat-template special token. Two tokenizers with
# the same fingerprint split this pipeline's text identically; works across implementations.
PROBE = ("L042 T-123.4 EPS WARN EPS_BATT_V 24.13 V lim 25.0..33.6 0x4002A1C0 "
         "café Über 1234567890 <|im_start|>")


def probe_fingerprint(encode) -> str:
    return "tok:" + hashlib.sha256(json.dumps(encode(PROBE)).encode()).hexdigest()[:12]


class VocabTokenizer:
    """Byte-level BPE built from a llama.cpp `ggml-vocab-*.gguf` file."""

    def __init__(self, name: str):
        import gguf
        from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers

        path = VOCAB_DIR / f"ggml-vocab-{name}.gguf"
        reader = gguf.GGUFReader(str(path))
        fields = reader.fields

        def strings(key):
            f = fields[key]
            return [bytes(f.parts[i]).decode("utf-8") for i in f.data]

        tokens = strings("tokenizer.ggml.tokens")
        merges = [tuple(m.split(" ", 1)) for m in strings("tokenizer.ggml.merges")]
        f = fields["tokenizer.ggml.pre"]
        pre = bytes(f.parts[f.data[0]]).decode()
        ttypes = [int(fields["tokenizer.ggml.token_type"].parts[i][0])
                  for i in fields["tokenizer.ggml.token_type"].data]

        vocab = {tok: i for i, tok in enumerate(tokens)}
        bpe = models.BPE(vocab=vocab, merges=merges, ignore_merges=(pre == "llama-bpe"))
        tk = Tokenizer(bpe)
        tk.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(PRE_TOKENIZER_REGEX[pre]), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ])
        tk.decoder = decoders.ByteLevel()
        # control / user-defined tokens (e.g. <|im_start|>) are single tokens in chat templates
        tk.add_special_tokens([t for t, ty in zip(tokens, ttypes) if ty in (3, 4)])
        self._tk = tk
        self.name = name
        self.fingerprint = probe_fingerprint(self.encode)

    def encode(self, text: str) -> list[int]:
        return self._tk.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self._tk.decode(ids, skip_special_tokens=False)

    def count(self, text: str) -> int:
        return len(self.encode(text))


class ServerTokenizer:
    """The tokenizer of the model loaded in a running llama-server."""

    def __init__(self, url: str):
        self.url = url.rstrip("/")
        self.name = "server"
        self.fingerprint = probe_fingerprint(self.encode)

    def encode(self, text: str) -> list[int]:
        out = _post_json(self.url + "/tokenize", {"content": text, "add_special": False, "parse_special": True})
        return out["tokens"]

    def decode(self, ids: list[int]) -> str:
        return _post_json(self.url + "/detokenize", {"tokens": ids})["content"]

    def count(self, text: str) -> int:
        return len(self.encode(text))


@lru_cache(maxsize=None)
def load_tokenizer(name: str):
    return VocabTokenizer(name)


def _get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read())


def _post_json(url: str, payload: dict, timeout: float = 600) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())
