# Texas Tech Scholarship SLM: a small decoder-only Transformer built from scratch

> **Fictional data disclaimer.** The project uses the name *Texas Tech University*, but every scholarship,
> dollar amount, GPA cut-off, deadline, office location, phone number (555 range) and email address in the
> knowledge base and corpus is **invented** for this course project. None of it describes real Texas Tech policy.

## What is in this folder

| Path | Contents (deliverable letter from the brief) |
|---|---|
| `TTU_Scholarship_SLM.ipynb` | Step-by-step walkthrough with every design decision explained and all outputs (c, e) |
| `data/knowledge_base.json` | Fictional knowledge base: 8 scholarships x 7 attributes + office facts (b) |
| `data/corpus_{train,val,test}.txt` | Synthetic pretraining corpus, split by document 90/5/5 (b) |
| `data/sft_train.jsonl` | 428 question-answer pairs for supervised fine-tuning, round 2 (main model) (b) |
| `data/sft_train_round1.jsonl` | 182 pairs used in SFT round 1 (comparison) (b) |
| `data/qa_eval.jsonl` | 2 x 62 held-out evaluation questions (Set 1 `eval_v1`, Set 2 `eval_v2`), wordings never used in SFT (b) |
| `data/cloze_probe.jsonl` | 48 fact-completion probes used in the research investigation (b) |
| `data/tokenizer.json` | BPE vocabulary (768 tokens) and merge list (d) |
| `data/dataset_stats.json` | Corpus size in documents, characters and words |
| `src/generate_data.py` | Dataset generation (templates x genres from the knowledge base) (c) |
| `src/tokenizer.py` | BPE tokenizer written from scratch: train, encode, decode, save, load (c) |
| `src/model.py` | Decoder-only Transformer: embeddings, sinusoidal positions, causal multi-head attention (W_Q, W_K, W_V, W_O), FFN, residuals, LayerNorm, LM head (c) |
| `src/train_pretrain.py` | Next-token pretraining with checkpoints and loss logs (c) |
| `src/train_sft.py` | Question-answer fine-tuning with answer-only loss (c) |
| `src/evaluate.py` | Test perplexity, before/after QA comparison, checkpoint study, samples, plots (c) |
| `src/generate.py` | Inference command-line tool (c, g) |
| `src/check_split.py` | Checks the train/validation/test split for leaked or copied text (explains why the loss curves overlap) |
| `checkpoints/pretrained.pt` | Model after pretraining (weights + config) (d) |
| `checkpoints/finetuned.pt` | Model after supervised fine-tuning, round 2 (weights + config) (d) |
| `checkpoints/finetuned_round1.pt` | Round-1 fine-tuned model, kept for the comparison |
| `checkpoints/pretrain_step*.pt` | Intermediate pretraining checkpoints for the research question |
| `results/` | Loss curves, training logs, generated samples, QA comparison tables, research results, split check (e) |

## Requirements

* Python 3.9 or newer
* `pip install torch numpy matplotlib` (add `jupyter` to open the notebook)
* Hardware: any laptop CPU. Inference needs under 200 MB of RAM and answers in well under a second.
  No GPU is needed. Retraining from scratch takes about 20 minutes on a 4-core CPU.

## Run the trained models (no retraining)

Run every command from this folder.

```bash
# 1. Continue text with the PRETRAINED model (temperature 0 = greedy, higher = more varied)
python src/generate.py --ckpt checkpoints/pretrained.pt --prompt "The Double T Presidential Scholarship" --temperature 0.8 --seed 1

# 2. Ask the FINE-TUNED model a question
python src/generate.py --ckpt checkpoints/finetuned.pt --question "What GPA do I need for the Masked Rider Leadership Award?"

# 3. Interactive chat: type a question, or start a line with '>' to continue raw text
python src/generate.py --ckpt checkpoints/finetuned.pt --interactive

# 4. Compare both checkpoints on the same question
python src/generate.py --ckpt checkpoints/pretrained.pt --question "When is the deadline for the First-Generation Raider Grant?"
python src/generate.py --ckpt checkpoints/finetuned.pt  --question "When is the deadline for the First-Generation Raider Grant?"
```

Options: `--max_new_tokens 80`, `--temperature 0.0`, `--top_k 40`, `--seed N`.

Example inputs that work well:

* `--prompt "Applications for the Caprock Engineering Excellence Scholarship"`
* `--prompt "From: Scholarship Coordinator\nTo: Academic Advisors\nSubject:"`
* `--question "How much is the High Plains Agriculture Scholarship worth?"`
* `--question "Who can apply for the Red Raider Transfer Pathway Scholarship?"`
* `--question "Where is the scholarship office located?"`

## Reproduce everything from scratch

```bash
python src/generate_data.py --seed 1728        # corpus, QA data, probes            (seconds)
python - <<'EOF'                                # tokenizer (vocab 768)              (seconds)
import sys; sys.path.insert(0, "src")
from tokenizer import BPETokenizer
BPETokenizer().train(open("data/corpus_train.txt").read(), 768).save("data/tokenizer.json")
EOF
python src/train_pretrain.py                    # pretraining, 2,500 steps          (~20 min CPU)
python src/train_sft.py --data data/sft_train_round1.jsonl --out checkpoints/finetuned_round1.pt --tag sft_round1
python src/train_sft.py                         # fine-tuning round 2, 12 epochs    (~30 s)
python src/evaluate.py                          # metrics, plots, samples           (~3 min)
```

Or open the notebook and set `RUN_TRAINING = True` in the first code cell.

## Model summary

| | |
|---|---|
| Architecture | Decoder-only Transformer, pre-LayerNorm, GELU FFN, tied input/output embeddings |
| Parameters | 1,924,224 |
| Vocabulary | 768 BPE tokens (3 special: `<|endoftext|>`, `<|pad|>`, `<|unk|>`) |
| d_model / heads / d_k | 192 / 6 / 32 |
| Layers / d_ff | 4 / 768 |
| Context length | 256 tokens |
| Positional encoding | Sinusoidal (fixed), token embedding scaled by sqrt(d_model) |
| Pretraining | 2,500 steps x 4,096 tokens, AdamW, lr 1e-3 cosine to 1e-4, warm-up 100, dropout 0.1 |
| Fine-tuning | 428 QA pairs (386 train / 42 dev), lr 3e-4, 12 epochs, answer-only loss |

The reasoning for every number is in the notebook (Steps 0 to 4).

## Headline results

| | Pretrained | SFT round 1 | SFT round 2 |
|---|---|---|---|
| Test loss / perplexity on held-out documents | 0.217 / 1.24 | 0.561 / 1.75 | 0.612 / 1.84 |
| QA accuracy, held-out Set 2 (fresh wordings) | 17.7 % | 64.5 % | 87.1 % |
| QA accuracy, held-out Set 1 | 32.3 % | 48.4 % | 91.9 % |
| Fact-completion probes (48) | 100 % | | |

Research question: facts emerge between pretraining steps 200 and 400, first as the right kind of value with the wrong scholarship, then correctly bound. See `results/cloze_by_checkpoint.png`.

### Why the training and validation loss curves almost overlap

The final train loss is 0.189 and validation loss is 0.222. `python src/check_split.py` checks this is not leakage:
no validation or test document is a copy of a training document, but 97 % of validation sentences also occur in
training, because every document is built from the same templates and facts. Sentences that never occur in training
score no worse (1.10 vs 1.20 nats per token, each sentence scored on its own), so the model learned the patterns
rather than memorising text. Validation loss is therefore a weak test of generalisation here, which is why the QA
evaluation uses question wordings never seen in training. Full numbers: `results/split_check.txt`.

## Data generation methodology (short)

1. Write a small fictional knowledge base (`data/knowledge_base.json`) for one office only.
2. Write 4 to 8 paraphrase templates per fact type with a generative AI assistant, then check them by hand.
3. Place the sentences in 12 document genres (policy, FAQ, staff email, advisor reply, notice, newsletter,
   minutes, checklist, social post, annual summary, comparison, office info).
4. Generate 2,400 unique documents with a fixed seed, shuffle, and split by whole document 90/5/5.
5. Build SFT questions and evaluation questions from separate template lists, so evaluation wording is unseen.

## Demonstration video

_Add the link here:_ 

## Deliverables checklist (brief section 9)

| | Deliverable | Where |
|---|---|---|
| a | Research report (5 to 7 pages) | Separate document (exported as PDF) |
| b | Synthetic dataset, knowledge base, methodology | `data/`, `src/generate_data.py`, section above |
| c | Source code | `src/` |
| d | Two checkpoints + tokenizer + config | `checkpoints/pretrained.pt`, `checkpoints/finetuned.pt`, `data/tokenizer.json` (config is stored inside each checkpoint) |
| e | Loss curves, logs, samples, findings | `results/` |
| f | Demo video (3 to 5 min) | Link above |
| g | README and run instructions | This file |
| h | Presentation | Slide deck (separate) |
| j | Reproducibility | Commands above run on CPU without retraining |
