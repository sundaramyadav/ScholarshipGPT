"""
Sanity check for the train / validation / test split (answers: "why do the train and
validation loss curves almost overlap?").

1. Exact copies: is any validation or test document identical to a training document?
2. Sentence overlap: how many validation/test sentences also occur word-for-word somewhere
   in the training split? (Expected to be high: the corpus is built from a fixed set of templates.)
3. Does the model do worse on the few validation/test sentences that never occur in training?
   If it had memorised training text, those sentences would get a much higher loss.

Run:  python src/check_split.py      (about 20 seconds on CPU)
Writes results/split_check.txt
"""
import os, random, re, sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, load_model, load_tokenizer


def docs(split):
    text = open(os.path.join(ROOT, "data", f"corpus_{split}.txt")).read()
    return [d.strip() for d in text.split("<|endoftext|>") if d.strip()]


def sentences(doc):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", doc) if len(s.strip()) > 15]


def ngrams(doc, n=8):
    w = doc.split()
    return [" ".join(w[i:i + n]) for i in range(len(w) - n + 1)]


@torch.no_grad()
def sentence_loss(model, tok, sents):
    tot, n = 0.0, 0
    for s in sents:
        ids = torch.tensor([[tok.eot_id] + tok.encode(s)])
        _, loss = model(ids[:, :-1], ids[:, 1:])
        k = ids.shape[1] - 1
        tot += loss.item() * k
        n += k
    return tot / n


def main():
    random.seed(1728)
    tr, va, te = docs("train"), docs("val"), docs("test")
    out = [f"documents: train {len(tr)}, val {len(va)}, test {len(te)}"]

    tr_set = set(tr)
    out.append(f"exact copies of a training document: val {sum(d in tr_set for d in va)}, "
               f"test {sum(d in tr_set for d in te)}")

    tr_sents = {s for d in tr for s in sentences(d)}
    tr_grams = {g for d in tr for g in ngrams(d)}
    for name, split in (("val", va), ("test", te)):
        ss = [s for d in split for s in sentences(d)]
        seen = sum(s in tr_sents for s in ss)
        gs = [g for d in split for g in ngrams(d)]
        out.append(f"{name}: {100 * seen / len(ss):.1f}% of sentences also appear in train; "
                   f"{100 * sum(g in tr_grams for g in gs) / len(gs):.1f}% of 8-word sequences appear in train")

    model, tok = load_model(os.path.join(ROOT, "checkpoints", "pretrained.pt")), load_tokenizer()
    model.eval()
    seen, unseen = [], []
    for d in va + te:
        for s in sentences(d):
            (seen if s in tr_sents else unseen).append(s)
    sample = random.sample(seen, min(300, len(seen)))
    out.append(f"loss per token, each sentence scored on its own (no document context): "
               f"sentences seen in train {sentence_loss(model, tok, sample):.3f} (300 sampled), "
               f"never seen in train {sentence_loss(model, tok, unseen):.3f} ({len(unseen)} sentences)")
    out.append("examples of never-seen sentences:")
    out += ["  " + s for s in unseen[:5]]

    text = "\n".join(out)
    print(text)
    open(os.path.join(ROOT, "results", "split_check.txt"), "w").write(text + "\n")


if __name__ == "__main__":
    main()
