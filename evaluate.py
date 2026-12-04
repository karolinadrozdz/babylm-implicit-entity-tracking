"""
Score Hugging Face causal language models on the implicit entity tracking task.

Each option is scored by the summed log-probability of its tokens after the story, as in the BabyLM causal
zero-shot scoring. An item is correct if the correct location scores highest; a tie between k options counts as 1/k.
GPT-BERT models are loaded and scored as causal (left-to-right) models.

The score of a model is its mean accuracy over levels C1-C5. Chance is 0.20.

Usage:
    python evaluate.py --models BabyLM-community/babylm-baseline-10m-gpt2
    python evaluate.py --models <model> [<model> ...] --out results/   # also save per-item scores
    python evaluate.py --models <model> --limit 2                      # quick test on a few items
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import stories

CHANCE = 1 / len(stories.LOCATIONS)
LEVELS = list(stories.OBJECTS_PER_LEVEL)


@torch.inference_mode()
def option_logprobs(model, tok, pairs, device):
    """Summed log-prob of each option given its prefix (tokens overlapping the option's characters)."""
    enc = tok([p + o for p, o in pairs], return_offsets_mapping=True, padding=True, return_tensors="pt")
    ids, attn, offs = enc.input_ids.to(device), enc.attention_mask.to(device), enc.offset_mapping.to(device)
    out = model(input_ids=ids, attention_mask=attn)
    logits = (out[0] if isinstance(out, tuple) else out.logits).float()  # GPT-BERT returns a tuple
    lp = torch.log_softmax(logits[:, :-1], -1).gather(-1, ids[:, 1:, None])[..., 0]
    start = torch.tensor([len(p) for p, _ in pairs], device=device)[:, None] + offs[:, :1, 0]
    in_option = (offs[:, 1:, 1] > start) & attn[:, 1:].bool()
    return (lp * in_option).sum(-1).tolist()


def accuracy(scores):
    best = max(scores)
    return (scores[0] == best) / scores.count(best)


def evaluate(name, items, batch_size, device, revision=None):
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True, revision=revision)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, trust_remote_code=True, revision=revision).to(device).eval()
    pairs = [(it["input_prefix"], o) for it in items for o in it["options"]]
    lps = []
    for i in range(0, len(pairs), batch_size):
        lps += option_logprobs(model, tok, pairs[i:i + batch_size], device)
        print(f"\r  {name}: {min(i + batch_size, len(pairs))}/{len(pairs)} options", end="", flush=True)
    print()
    k = len(stories.LOCATIONS)
    return [dict(id=it["id"], complexity=it["complexity"], logprobs=lps[j * k:(j + 1) * k],
                 accuracy=accuracy(lps[j * k:(j + 1) * k])) for j, it in enumerate(items)]


def summary(rows):
    """Accuracy per level, the SCORE (mean over levels) and, for reference, the mean over items."""
    levels = {f"C{c}": sum(r["accuracy"] for r in rows if r["complexity"] == c) /
              sum(r["complexity"] == c for r in rows) for c in LEVELS}
    return dict(score=sum(levels.values()) / len(levels), levels=levels,
                item_mean=sum(r["accuracy"] for r in rows) / len(rows), n_items=len(rows))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", required=True, help="Hugging Face model ids or local paths")
    p.add_argument("--revision", default=None, help="model revision / checkpoint branch (same for all models)")
    p.add_argument("--seed", type=int, default=stories.SEED)
    p.add_argument("--limit", type=int, default=None, help="quick test: only the first N items of every (level, object) cell")
    p.add_argument("--batch-size", type=int, default=32, help="sequences per forward pass")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, help="write <out>/<model>.jsonl (per item) and <out>/<model>_summary.json")
    args = p.parse_args()

    items = stories.generate(args.seed)
    if args.limit:  # the first N items of every cell of the full set
        items = [it for it in items if int(it["id"].rsplit("_", 1)[1]) < args.limit]
    print(f"{len(items)} items x {len(stories.LOCATIONS)} options, device {args.device}")
    for name in args.models:
        rows = evaluate(name, items, args.batch_size, args.device, args.revision)
        s = summary(rows)
        print(f"\n{name}\n  " + "  ".join(f"{c} {v:.3f}" for c, v in s["levels"].items()) +
              f"\n  SCORE {s['score']:.3f}  (mean over levels; chance {CHANCE:.2f})")
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            stem = name.rstrip("/").split("/")[-1]
            (args.out / f"{stem}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            (args.out / f"{stem}_summary.json").write_text(
                json.dumps(dict(model=name, revision=args.revision, seed=args.seed, **s), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
