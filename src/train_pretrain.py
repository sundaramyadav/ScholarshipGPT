"""
Step 4 - Pretraining with next-token prediction.

Reads data/corpus_{train,val}.txt and data/tokenizer.json, trains GPT from random weights,
logs train/val loss, saves checkpoints to checkpoints/.

Run:  python src/train_pretrain.py            (about 15-20 minutes on a 4-core laptop CPU)
"""
import argparse, csv, json, math, os, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GPT, GPTConfig
from tokenizer import BPETokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULTS = dict(
    vocab_size=768, block_size=256, n_layer=4, n_head=6, d_model=192, d_ff=768, dropout=0.1,
    batch_size=16, max_steps=2500, lr=1e-3, min_lr=1e-4, warmup=100, weight_decay=0.1,
    grad_clip=1.0, eval_every=100, eval_batches=20, save_steps=[100, 150, 200, 250, 300, 350, 400, 450, 500, 750, 1000, 1500, 2000, 2500],
    seed=1728,
)


def encode_file(tok, path):
    return torch.tensor(tok.encode(open(path).read()), dtype=torch.long)


def get_batch(data, block, bs, gen):
    """Random contiguous windows. x = tokens[i:i+T], y = tokens[i+1:i+T+1] (shift by one)."""
    ix = torch.randint(len(data) - block - 1, (bs,), generator=gen)
    x = torch.stack([data[i:i + block] for i in ix])
    y = torch.stack([data[i + 1:i + block + 1] for i in ix])
    return x, y


def lr_at(step, a):
    """Linear warm-up, then cosine decay from lr to min_lr."""
    if step < a["warmup"]:
        return a["lr"] * (step + 1) / a["warmup"]
    p = (step - a["warmup"]) / max(1, a["max_steps"] - a["warmup"])
    return a["min_lr"] + 0.5 * (a["lr"] - a["min_lr"]) * (1 + math.cos(math.pi * p))


@torch.no_grad()
def estimate_loss(model, data, a, gen):
    model.eval()
    losses = []
    for _ in range(a["eval_batches"]):
        x, y = get_batch(data, a["block_size"], a["batch_size"], gen)
        losses.append(model(x, y)[1].item())
    model.train()
    return float(np.mean(losses))


@torch.no_grad()
def full_loss(model, data, block):
    """Exact average next-token loss over a whole split using non-overlapping windows."""
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(data) - 1 - block, block):
        x = data[i:i + block].unsqueeze(0)
        y = data[i + 1:i + block + 1].unsqueeze(0)
        tot += model(x, y)[1].item() * block
        n += block
    model.train()
    return tot / n


def save_ckpt(path, model, cfg, step, extra=None):
    torch.save({"model": model.state_dict(), "config": cfg.to_dict(), "step": step, **(extra or {})}, path)


def main():
    ap = argparse.ArgumentParser()
    for k, v in DEFAULTS.items():
        if not isinstance(v, list):
            ap.add_argument(f"--{k}", type=type(v), default=v)
    a = vars(ap.parse_args())
    a["save_steps"] = DEFAULTS["save_steps"]
    torch.manual_seed(a["seed"])
    gen = torch.Generator().manual_seed(a["seed"])
    egen = torch.Generator().manual_seed(0)

    tok = BPETokenizer.load(os.path.join(ROOT, "data", "tokenizer.json"))
    train = encode_file(tok, os.path.join(ROOT, "data", "corpus_train.txt"))
    val = encode_file(tok, os.path.join(ROOT, "data", "corpus_val.txt"))
    print(f"train tokens {len(train):,}  val tokens {len(val):,}  vocab {len(tok)}")

    cfg = GPTConfig(vocab_size=len(tok), block_size=a["block_size"], n_layer=a["n_layer"], n_head=a["n_head"],
                    d_model=a["d_model"], d_ff=a["d_ff"], dropout=a["dropout"])
    model = GPT(cfg)
    print(f"parameters {model.num_params():,}")

    # weight decay on matrices only (not LayerNorm gains / biases)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}], lr=a["lr"], betas=(0.9, 0.99))

    os.makedirs(os.path.join(ROOT, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    log_path = os.path.join(ROOT, "results", "pretrain_log.csv")
    log = open(log_path, "w", newline="")
    w = csv.writer(log)
    w.writerow(["step", "lr", "train_loss", "val_loss", "elapsed_s"])
    best, t0 = 1e9, time.time()
    run_loss = None
    for step in range(a["max_steps"] + 1):
        if step % a["eval_every"] == 0 or step == a["max_steps"]:
            tl = estimate_loss(model, train, a, egen)
            vl = estimate_loss(model, val, a, egen)
            w.writerow([step, f"{lr_at(step, a):.6f}", f"{tl:.4f}", f"{vl:.4f}", f"{time.time() - t0:.1f}"])
            log.flush()
            print(f"step {step:5d} | lr {lr_at(step, a):.2e} | train {tl:.4f} | val {vl:.4f} | "
                  f"ppl {math.exp(vl):.2f} | {time.time() - t0:.0f}s", flush=True)
            if vl < best:
                best = vl
                save_ckpt(os.path.join(ROOT, "checkpoints", "pretrain_best.pt"), model, cfg, step,
                          {"val_loss": vl})
        if step in a["save_steps"]:
            save_ckpt(os.path.join(ROOT, "checkpoints", f"pretrain_step{step}.pt"), model, cfg, step)
        if step == a["max_steps"]:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a)
        x, y = get_batch(train, a["block_size"], a["batch_size"], gen)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), a["grad_clip"])
        opt.step()

    save_ckpt(os.path.join(ROOT, "checkpoints", "pretrained.pt"), model, cfg, a["max_steps"])
    json.dump(a, open(os.path.join(ROOT, "results", "pretrain_hparams.json"), "w"), indent=2)
    print(f"done in {time.time() - t0:.0f}s, best val {best:.4f}")


if __name__ == "__main__":
    main()
