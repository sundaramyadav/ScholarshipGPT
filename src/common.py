"""Shared helpers: load a checkpoint + tokenizer, format QA prompts, score answers."""
import json, os, re, sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GPT, GPTConfig
from tokenizer import BPETokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_model(ckpt_path, device="cpu"):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = GPT(GPTConfig(**ck["config"]))
    model.load_state_dict(ck["model"])
    model.eval()
    return model


def load_tokenizer(path=None):
    return BPETokenizer.load(path or os.path.join(ROOT, "data", "tokenizer.json"))


def qa_prompt(question):
    return f"Question: {question}\nAnswer:"


def read_jsonl(path):
    return [json.loads(l) for l in open(path)]


@torch.no_grad()
def complete(model, tok, prompt, max_new_tokens=60, temperature=0.0, top_k=None, stop_at_newline=False, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
    ids = torch.tensor([tok.encode(prompt)], dtype=torch.long)
    out = model.generate(ids, max_new_tokens, temperature=temperature, top_k=top_k, stop_id=tok.eot_id)
    text = tok.decode(out[0, ids.shape[1]:].tolist())
    text = text.split("<|endoftext|>")[0]
    if stop_at_newline:
        text = text.strip("\n").split("\n")[0]
    return text


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


def is_correct(answer, key):
    a, k = norm(answer), norm(key)
    if k in ("yes", "no"):   # renewal questions: accept an explicit yes/no or an unambiguous statement
        neg = any(x in a for x in ("not renewable", "one-year award", "cannot be renewed", "one year only"))
        pos = any(x in a for x in ("renewable for", "can be renewed", "may hold", "to keep")) and not neg
        return a.startswith(k) or (neg if k == "no" else pos)
    return k in a
