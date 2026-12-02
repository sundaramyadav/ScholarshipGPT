"""
Inference CLI - load a trained checkpoint and generate text from a prompt. No retraining needed.

Examples
  # free text continuation with the pretrained model
  python src/generate.py --ckpt checkpoints/pretrained.pt --prompt "The Double T Presidential Scholarship" --temperature 0.8

  # question answering with the fine-tuned model (wraps the question in the QA template)
  python src/generate.py --ckpt checkpoints/finetuned.pt --question "What GPA do I need for the Masked Rider Leadership Award?"

  # interactive mode
  python src/generate.py --ckpt checkpoints/finetuned.pt --interactive
"""
import argparse, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, complete, load_model, load_tokenizer, qa_prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "checkpoints", "finetuned.pt"))
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "data", "tokenizer.json"))
    ap.add_argument("--prompt", help="raw text to continue")
    ap.add_argument("--question", help="question to answer (uses 'Question: ...\\nAnswer:' template)")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--max_new_tokens", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy decoding")
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()

    tok = load_tokenizer(a.tokenizer)
    model = load_model(a.ckpt)
    print(f"loaded {a.ckpt}: {model.num_params():,} parameters, config {model.cfg.to_dict()}", file=sys.stderr)

    def run(prompt, is_q):
        text = qa_prompt(prompt) if is_q else prompt
        out = complete(model, tok, text, a.max_new_tokens, a.temperature, a.top_k if a.temperature > 0 else None,
                       stop_at_newline=is_q, seed=a.seed)
        return out.strip() if is_q else prompt + out

    if a.interactive:
        print("Type a question (or start a line with '>' for raw text continuation). Ctrl-D to quit.")
        for line in sys.stdin:
            line = line.strip()
            if line:
                print(run(line[1:].strip(), False) if line.startswith(">") else run(line, True), "\n")
    elif a.question:
        print(run(a.question, True))
    elif a.prompt is not None:
        print(run(a.prompt, False))
    else:
        ap.error("give --prompt, --question or --interactive")


if __name__ == "__main__":
    main()
