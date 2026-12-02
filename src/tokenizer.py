"""
Step 2 - Tokenization: a small Byte-Pair-Encoding (BPE) tokenizer written from scratch.

How it works
  1. Pre-tokenize text into chunks with a GPT-2 style regex (a word with its leading space,
     a run of digits, a run of punctuation, or whitespace). Merges never cross chunk borders.
  2. Start from single characters. Repeatedly find the most frequent adjacent pair of symbols
     inside chunks and merge it into a new symbol. Each merge adds one vocabulary entry.
  3. Stop when the vocabulary reaches `vocab_size`.
  4. Encoding replays the merges in the order they were learned; decoding concatenates strings.

Token IDs: 0..(n_special-1) are special tokens, then single characters, then merged symbols.
The vocabulary size |V| fixes two matrix shapes in the model:
  token embedding E  : |V| x d_model   (one learned row per token ID)
  LM head W_out      : d_model x |V|   (one logit per token ID)
"""
import json, re
from collections import Counter

PAT = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?\d+| ?[^\sA-Za-z\d]+|\s+(?!\S)|\s+""")
SPECIALS = ["<|endoftext|>", "<|pad|>", "<|unk|>"]


class BPETokenizer:
    def __init__(self):
        self.merges = []          # list of (a, b) pairs in learned order
        self.vocab = []           # id -> string
        self.stoi = {}            # string -> id
        self._cache = {}

    # ------------------------------------------------------------------ training
    def train(self, text, vocab_size=1024, verbose=False):
        text = text.replace(SPECIALS[0], " ")
        chunks = Counter(PAT.findall(text))
        words = {w: list(w) for w in chunks}             # chunk -> current symbol list
        chars = sorted({c for w in chunks for c in w})
        self.vocab = SPECIALS + chars
        self.merges = []
        while len(self.vocab) < vocab_size:
            pairs = Counter()
            for w, freq in chunks.items():
                sym = words[w]
                for i in range(len(sym) - 1):
                    pairs[(sym[i], sym[i + 1])] += freq
            if not pairs:
                break
            (a, b), cnt = pairs.most_common(1)[0]
            if cnt < 2:            # a merge seen once is memorisation, not a pattern
                break
            self.merges.append((a, b))
            self.vocab.append(a + b)
            for w in chunks:
                sym = words[w]
                if len(sym) < 2:
                    continue
                out, i = [], 0
                while i < len(sym):
                    if i < len(sym) - 1 and sym[i] == a and sym[i + 1] == b:
                        out.append(a + b); i += 2
                    else:
                        out.append(sym[i]); i += 1
                words[w] = out
            if verbose and len(self.merges) % 200 == 0:
                print(f"  merge {len(self.merges)}: {a!r}+{b!r} (count {cnt})")
        self._build()
        return self

    def _build(self):
        self.stoi = {s: i for i, s in enumerate(self.vocab)}
        self.ranks = {p: i for i, p in enumerate(self.merges)}
        self._cache = {}

    # ------------------------------------------------------------------ encode / decode
    def _encode_chunk(self, chunk):
        if chunk in self._cache:
            return self._cache[chunk]
        sym = list(chunk)
        while len(sym) > 1:
            best = min(((self.ranks.get((sym[i], sym[i + 1]), 1e18), i) for i in range(len(sym) - 1)))
            if best[0] == 1e18:
                break
            i = best[1]
            sym = sym[:i] + [sym[i] + sym[i + 1]] + sym[i + 2:]
        unk = self.stoi["<|unk|>"]
        ids = [self.stoi.get(s, unk) for s in sym]
        self._cache[chunk] = ids
        return ids

    def encode(self, text):
        ids = []
        parts = text.split(SPECIALS[0])
        for j, part in enumerate(parts):
            for ch in PAT.findall(part):
                ids.extend(self._encode_chunk(ch))
            if j < len(parts) - 1:
                ids.append(self.stoi[SPECIALS[0]])
        return ids

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids if self.vocab[i] not in ("<|pad|>",))

    @property
    def eot_id(self):
        return self.stoi[SPECIALS[0]]

    @property
    def pad_id(self):
        return self.stoi[SPECIALS[1]]

    def __len__(self):
        return len(self.vocab)

    # ------------------------------------------------------------------ save / load
    def save(self, path):
        json.dump({"vocab": self.vocab, "merges": self.merges}, open(path, "w"))

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        t = cls()
        t.vocab = d["vocab"]
        t.merges = [tuple(m) for m in d["merges"]]
        t._build()
        return t
