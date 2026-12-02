"""
Steps 5, 7 and 8 - Evaluation, before/after SFT comparison and the research investigation.

Produces in results/:
  test_metrics.json              held-out test loss / perplexity for both models
  cloze_by_checkpoint.csv        fact-completion accuracy at every saved pretraining checkpoint
  cloze_details.csv              every probe, every checkpoint, the generated continuation
  qa_comparison.csv              every evaluation question: pretrained answer vs fine-tuned answer
  qa_summary.json                accuracy by model and by attribute
  checkpoint_samples.txt         the same prompt generated at each checkpoint
  temperature_samples.txt        generations at several temperatures
  generation_samples.txt         prompts (seen and unseen) and outputs, for the report
  *.png                          loss curves and result plots

Run:  python src/evaluate.py
"""
import csv, glob, json, math, os, re, sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, complete, is_correct, load_model, load_tokenizer, qa_prompt, read_jsonl
from train_pretrain import full_loss

RES = os.path.join(ROOT, "results")
CK = os.path.join(ROOT, "checkpoints")
BLUE, ORANGE, GRAY = "#2a6fdb", "#e07b39", "#888888"


def attr(fact):
    return fact.split(".")[1]


def step_of(p):
    return int(re.search(r"step(\d+)", p).group(1))


def plot_pretrain_curve():
    """Left: whole run. Right: zoom on steps >= 500, where the small train/validation gap is visible."""
    rows = list(csv.DictReader(open(os.path.join(RES, "pretrain_log.csv"))))
    s = [int(r["step"]) for r in rows]
    tr = [float(r["train_loss"]) for r in rows]
    va = [float(r["val_loss"]) for r in rows]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    for ax in (a, b):
        ax.plot(s, tr, color=BLUE, label="train")
        ax.plot(s, va, color=ORANGE, label="validation")
        ax.set_xlabel("optimizer step"); ax.grid(alpha=.3)
    a.set_ylabel("cross-entropy loss (nats/token)"); a.set_title("Whole run"); a.legend()
    k = [i for i, x in enumerate(s) if x >= 500]
    b.set_xlim(500, s[-1]); b.set_ylim(0.17, 0.36)
    b.fill_between([s[i] for i in k], [tr[i] for i in k], [va[i] for i in k], color=GRAY, alpha=.2)
    b.annotate(f"final gap {va[-1] - tr[-1]:.3f}", xy=(s[-1], (va[-1] + tr[-1]) / 2), xytext=(1500, 0.30),
               arrowprops=dict(arrowstyle="->", color=GRAY))
    b.set_title("Zoom: steps 500 to 2,500")
    fig.suptitle("Pretraining loss"); fig.tight_layout()
    fig.savefig(os.path.join(RES, "pretrain_loss.png"), dpi=150); plt.close(fig)


def plot_sft_curve():
    plt.figure(figsize=(6.5, 4))
    for tag, c, lab in [("sft_round1", ORANGE, "round 1"), ("sft", BLUE, "round 2")]:
        rows = list(csv.DictReader(open(os.path.join(RES, f"{tag}_log.csv"))))
        e = [int(r["epoch"]) for r in rows]
        plt.plot(e, [float(r["train_loss"]) for r in rows], "o-", color=c, label=f"{lab} train")
        plt.plot(e, [float(r["dev_loss"]) for r in rows], "s--", color=c, alpha=.7, label=f"{lab} dev")
    plt.yscale("log"); plt.xlabel("epoch"); plt.ylabel("answer-token cross-entropy (log scale)")
    plt.title("Supervised fine-tuning loss"); plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(os.path.join(RES, "sft_loss.png"), dpi=150); plt.close()


def main():
    tok = load_tokenizer()
    test = torch.tensor(tok.encode(open(os.path.join(ROOT, "data", "corpus_test.txt")).read()))
    val = torch.tensor(tok.encode(open(os.path.join(ROOT, "data", "corpus_val.txt")).read()))
    pre = load_model(os.path.join(CK, "pretrained.pt"))
    ft = load_model(os.path.join(CK, "finetuned.pt"))
    ft1 = load_model(os.path.join(CK, "finetuned_round1.pt"))
    T = pre.cfg.block_size
    kb = json.load(open(os.path.join(ROOT, "data", "knowledge_base.json")))

    # ---------------- held-out loss -----------------
    m = {}
    for name, mod in [("pretrained", pre), ("finetuned_round1", ft1), ("finetuned", ft)]:
        tl, vl = full_loss(mod, test, T), full_loss(mod, val, T)
        m[name] = {"test_loss": tl, "test_ppl": math.exp(tl), "val_loss": vl, "val_ppl": math.exp(vl)}
    m["test_tokens"], m["uniform_baseline_loss"] = len(test), math.log(len(tok))
    json.dump(m, open(os.path.join(RES, "test_metrics.json"), "w"), indent=2)
    print(json.dumps(m, indent=2))

    # ---------------- research: fact recall across checkpoints -----------------
    probes = read_jsonl(os.path.join(ROOT, "data", "cloze_probe.jsonl"))
    ckpts = sorted(glob.glob(os.path.join(CK, "pretrain_step*.pt")), key=step_of)
    by_ck, details = [], []
    sample_prompt = "The deadline to apply for the Caprock Engineering Excellence Scholarship is"
    ck_samples = []
    for p in ckpts:
        st = step_of(p)
        mod = load_model(p)
        per_attr = defaultdict(list)
        swaps = 0
        for pr in probes:
            out = complete(mod, tok, pr["prompt"], max_new_tokens=48, temperature=0.0)
            ok = is_correct(out, pr["key"])
            # "swap" = wrong, but the output holds the SAME attribute of a DIFFERENT scholarship
            ent, k = pr["fact"].split(".")
            swap = (not ok) and any(sch[k].lower() in out.lower() for sch in kb["scholarships"] if sch["id"] != ent)
            swaps += swap
            per_attr[attr(pr["fact"])].append(ok)
            details.append({"step": st, "fact": pr["fact"], "prompt": pr["prompt"], "key": pr["key"],
                            "output": out.strip(), "correct": int(ok), "swap": int(swap)})
        allv = [x for v in per_attr.values() for x in v]
        row = {"step": st, "val_loss": round(full_loss(mod, val, T), 4),
               "cloze_acc": sum(allv) / len(allv), "swap_rate": swaps / len(allv)}
        row.update({f"acc_{k}": sum(v) / len(v) for k, v in per_attr.items()})
        by_ck.append(row)
        torch.manual_seed(0)
        ck_samples.append(f"--- step {st} (val loss {row['val_loss']}) ---\n{sample_prompt}"
                          f"{complete(mod, tok, sample_prompt, 40, temperature=0.0)}\n")
        print(f"checkpoint {st}: cloze acc {row['cloze_acc']:.2f}")
    with open(os.path.join(RES, "cloze_by_checkpoint.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(by_ck[-1].keys())); w.writeheader(); w.writerows(by_ck)
    with open(os.path.join(RES, "cloze_details.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(details[0].keys())); w.writeheader(); w.writerows(details)
    open(os.path.join(RES, "checkpoint_samples.txt"), "w").write("\n".join(ck_samples))

    attrs = [k[4:] for k in by_ck[-1] if k.startswith("acc_")]
    ax1_twin = None
    fig, ax1 = plt.subplots(figsize=(7, 4.2))
    xs = [r["step"] for r in by_ck]
    for k in attrs:
        ax1.plot(xs, [r[f"acc_{k}"] for r in by_ck], marker="o", lw=1.2, alpha=.8, label=k)
    ax1.plot(xs, [r["cloze_acc"] for r in by_ck], color="black", lw=2.5, marker="s", label="all facts")
    ax1.plot(xs, [r["swap_rate"] for r in by_ck], color="red", lw=1.8, ls="--", marker="x",
             label="wrong: another scholarship's value")
    ax1.set_xscale("log"); ax1.set_xticks(xs); ax1.set_xticklabels([str(x) for x in xs], rotation=60, fontsize=8)
    ax1.minorticks_off()
    ax1.set_xlabel("pretraining step (log scale)"); ax1.set_ylabel("fact-completion accuracy (greedy)")
    ax1.set_ylim(-0.03, 1.03); ax1.grid(alpha=.3); ax1.legend(fontsize=8, ncol=2, loc="lower right")
    ax1.set_title("When does the model learn each kind of fact?")
    plt.tight_layout(); plt.savefig(os.path.join(RES, "cloze_by_checkpoint.png"), dpi=150); plt.close()

    # ---------------- QA before vs after fine-tuning -----------------
    ev = read_jsonl(os.path.join(ROOT, "data", "qa_eval.jsonl"))
    sft_rows = read_jsonl(os.path.join(ROOT, "data", "sft_train.jsonl"))
    models = [("pretrained", pre), ("finetuned_round1", ft1), ("finetuned", ft)]
    sets = [("eval_v1", [r for r in ev if r["kind"] == "eval_v1"]),
            ("eval_v2", [r for r in ev if r["kind"] == "eval_v2"]),
            ("sft_seen", sft_rows)]
    # all knowledge-base values, for error analysis
    vals = {}
    for sch in kb["scholarships"]:
        for k in ["amount", "gpa", "audience", "deadline", "requirement", "awards"]:
            vals[(sch["id"], k)] = sch[k]
    names = {sch["id"]: sch["name"] for sch in kb["scholarships"]}

    def error_type(answer, fact):
        ent, k = fact.split(".")
        if ent == "office":
            return "office_wrong"
        a_ = answer.lower()
        if names[ent].lower() not in a_ and not any(n.lower() in a_ for n in names.values()):
            return "no_entity"
        other_ent = [e for e in names if e != ent and names[e].lower() in a_]
        if other_ent:
            return "wrong_scholarship"
        if any(v.lower() in a_ for (e, kk), v in vals.items() if e == ent and kk != k) or "renewable" in a_ or "one-year" in a_:
            return "right_scholarship_wrong_attribute"
        if k != "renew" and any(v.lower() in a_ for (e, kk), v in vals.items() if kk == k and e != ent):
            return "wrong_value_from_other_scholarship"
        return "other"

    qa_rows, summ, errs = [], {}, {}
    for set_name, rows in sets:
        acc = {n: defaultdict(list) for n, _ in models}
        for r in rows:
            rec = {"set": set_name, "question": r["question"], "key": r["key"], "fact": r["fact"]}
            for name, mod in models:
                out = complete(mod, tok, qa_prompt(r["question"]), 50, temperature=0.0, stop_at_newline=True).strip()
                ok = is_correct(out, r["key"])
                acc[name][attr(r["fact"]) if not r["fact"].startswith("office") else "office"].append(ok)
                rec[f"{name}_answer"], rec[f"{name}_correct"] = out, int(ok)
                if not ok and set_name != "sft_seen":
                    e = errs.setdefault(f"{set_name}/{name}", defaultdict(int))
                    e[error_type(out, r["fact"])] += 1
            qa_rows.append(rec)
        summ[set_name] = {}
        for name in acc:
            allv = [x for v in acc[name].values() for x in v]
            summ[set_name][name] = {"accuracy": sum(allv) / len(allv), "n": len(allv),
                                    "by_attribute": {k: sum(v) / len(v) for k, v in acc[name].items()}}
    summ["error_types"] = {k: dict(v) for k, v in errs.items()}
    with open(os.path.join(RES, "qa_comparison.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(qa_rows[0].keys())); w.writeheader(); w.writerows(qa_rows)
    json.dump(summ, open(os.path.join(RES, "qa_summary.json"), "w"), indent=2)
    print(json.dumps({s_: {n: round(v["accuracy"], 3) for n, v in d.items()} for s_, d in summ.items() if s_ != "error_types"}, indent=2))
    print(json.dumps(summ["error_types"], indent=1))

    import numpy as np
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    labels = {"pretrained": "pretrained only", "finetuned_round1": "SFT round 1 (182 pairs)", "finetuned": "SFT round 2 (428 pairs)"}
    colors = {"pretrained": GRAY, "finetuned_round1": ORANGE, "finetuned": BLUE}
    for ax, set_name, title in [(axes[0], "eval_v1", "Held-out set 1"), (axes[1], "eval_v2", "Held-out set 2 (fresh, never inspected)")]:
        ks = list(summ[set_name]["finetuned"]["by_attribute"].keys())
        x = np.arange(len(ks))
        for i, (name, _) in enumerate(models):
            ax.bar(x + (i - 1) * .27, [summ[set_name][name]["by_attribute"][k] for k in ks], .27,
                   color=colors[name], label=f"{labels[name]}: {summ[set_name][name]['accuracy']:.0%}")
        ax.set_xticks(x); ax.set_xticklabels(ks, rotation=25); ax.set_ylim(0, 1.1); ax.set_title(title)
        ax.grid(axis="y", alpha=.3); ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False)
    axes[0].set_ylabel("accuracy (unseen question wordings)")
    plt.tight_layout(); plt.savefig(os.path.join(RES, "qa_before_after.png"), dpi=150); plt.close()

    # ---------------- temperature & generation samples -----------------
    out = []
    for prompt in ["The Double T Presidential Scholarship", "From: Scholarship Coordinator\nTo: Academic Advisors\nSubject:",
                   "Students who want to apply for scholarships at Texas Tech"]:
        for t in [0.0, 0.5, 0.8, 1.0, 1.5]:
            g = complete(pre, tok, prompt, 70, temperature=t, top_k=None, seed=1)
            out.append(f"[T={t}] {prompt}{g}\n")
    open(os.path.join(RES, "temperature_samples.txt"), "w").write("\n".join(out))

    gen = []
    pretrain_prompts = [
        "The High Plains Agriculture Scholarship",                       # familiar opening
        "Q: When are Leadership Award applications due?\nA:",          # FAQ style, seen format
        "ATTENTION RED RAIDERS!\nRaider Graduate Research Fellowship\n\n",
        "My roommate told me about a scholarship for transfer students.",  # not a corpus opening
        "The Lubbock weather is",                                       # out of domain
    ]
    for p in pretrain_prompts:
        gen.append(f"[pretrained, T=0.8] {p}{complete(pre, tok, p, 70, temperature=0.8, top_k=40, seed=7)}\n")
    qa_prompts = ["What is the minimum GPA for the Masked Rider Leadership Award?",
                  "How much does the First-Generation Raider Grant pay?",
                  "I'm a transfer student. Which scholarship should I look at?",
                  "Who do I call with questions about my application?",
                  "What is the capital of France?"]
    for q in qa_prompts:
        for name, mod in models:
            gen.append(f"[{name}, greedy] Q: {q}\n  -> {complete(mod, tok, qa_prompt(q), 50, 0.0, stop_at_newline=True).strip()}\n")
    open(os.path.join(RES, "generation_samples.txt"), "w").write("\n".join(gen))

    plot_pretrain_curve()
    plot_sft_curve()
    print("evaluation complete")


if __name__ == "__main__":
    main()
