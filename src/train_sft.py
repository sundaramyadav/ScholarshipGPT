"""
Step 6 - Supervised fine-tuning (SFT) for question answering.

Starts from the pretrained checkpoint and continues training with the SAME next-token objective,
but on "Question: ...\\nAnswer: ...<|endoftext|>" examples, and the loss is computed only on the
answer tokens (prompt tokens are masked out), so the model learns to produce answers, not questions.

Run:  python src/train_sft.py                       (round 2, main model -> checkpoints/finetuned.pt)
      python src/train_sft.py --data data/sft_train_round1.jsonl --out checkpoints/finetuned_round1.pt --tag sft_round1
"""
import argparse, csv, json, os, random, sys, time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, load_model, load_tokenizer, qa_prompt, read_jsonl


def build_examples(tok, rows, block):
    ex = []
    for r in rows:
        p = tok.encode(qa_prompt(r["question"]))
        a = tok.encode(" " + r["answer"]) + [tok.eot_id]
        ids = (p + a)[:block + 1]
        mask = [0] * len(p) + [1] * len(a)
        ex.append((ids, mask[:len(ids)]))
    return ex


def collate(batch, pad_id):
    T = max(len(i) for i, _ in batch) - 1
    X = torch.full((len(batch), T), pad_id, dtype=torch.long)
    Y = torch.full((len(batch), T), pad_id, dtype=torch.long)
    M = torch.zeros((len(batch), T), dtype=torch.long)
    for b, (ids, m) in enumerate(batch):
        n = len(ids) - 1
        X[b, :n] = torch.tensor(ids[:-1])
        Y[b, :n] = torch.tensor(ids[1:])
        M[b, :n] = torch.tensor(m[1:])   # mask aligned to the target position
    return X, Y, M


@torch.no_grad()
def eval_loss(model, ex, pad_id, bs=32):
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(ex), bs):
        X, Y, M = collate(ex[i:i + bs], pad_id)
        _, l = model(X, Y, M)
        tot += l.item() * M.sum().item()
        n += M.sum().item()
    model.train()
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=os.path.join(ROOT, "checkpoints", "pretrained.pt"))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1728)
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "sft_train.jsonl"))
    ap.add_argument("--out", default=os.path.join(ROOT, "checkpoints", "finetuned.pt"))
    ap.add_argument("--tag", default="sft")
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)

    tok = load_tokenizer()
    model = load_model(a.init)
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = a.dropout
    model.train()
    block = model.cfg.block_size

    rows = read_jsonl(a.data)
    random.shuffle(rows)
    n_dev = max(1, len(rows) // 10)          # 10% dev split to watch for overfitting during SFT
    dev, train = rows[:n_dev], rows[n_dev:]
    tr_ex, dev_ex = build_examples(tok, train, block), build_examples(tok, dev, block)
    print(f"SFT train {len(tr_ex)}  dev {len(dev_ex)}")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.99), weight_decay=0.01)
    log = csv.writer(open(os.path.join(ROOT, "results", f"{a.tag}_log.csv"), "w", newline=""))
    log.writerow(["epoch", "step", "train_loss", "dev_loss"])
    step, t0 = 0, time.time()
    log.writerow([0, 0, f"{eval_loss(model, tr_ex, tok.pad_id):.4f}", f"{eval_loss(model, dev_ex, tok.pad_id):.4f}"])
    best = 1e9
    for ep in range(1, a.epochs + 1):
        random.shuffle(tr_ex)
        for i in range(0, len(tr_ex), a.batch_size):
            X, Y, M = collate(tr_ex[i:i + a.batch_size], tok.pad_id)
            _, loss = model(X, Y, M)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
        tl, dl = eval_loss(model, tr_ex, tok.pad_id), eval_loss(model, dev_ex, tok.pad_id)
        log.writerow([ep, step, f"{tl:.4f}", f"{dl:.4f}"])
        print(f"epoch {ep:2d} | step {step:4d} | train {tl:.4f} | dev {dl:.4f} | {time.time() - t0:.0f}s", flush=True)
        if dl < best:
            best = dl
            torch.save({"model": model.state_dict(), "config": model.cfg.to_dict(), "epoch": ep, "dev_loss": dl,
                        "init": os.path.basename(a.init)}, a.out)
    json.dump(vars(a), open(os.path.join(ROOT, "results", f"{a.tag}_hparams.json"), "w"), indent=2)
    print(f"best dev loss {best:.4f}; saved {a.out}")


if __name__ == "__main__":
    main()
