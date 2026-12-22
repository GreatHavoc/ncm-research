"""Rank NCM samples with GPT-2 perplexity and simple completion checks."""

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def score_text(model, tokenizer, text):
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
    encoded = {key: value.to(model.device) for key, value in encoded.items()}
    with torch.no_grad():
        output = model(**encoded, labels=encoded["input_ids"])
    loss = output.loss.item()
    return loss, math.exp(loss)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("artifacts/tinystories/ranked.json"))
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).eval()
    candidates = []
    for path in args.inputs:
        data = json.loads(path.read_text(encoding="utf-8"))
        for index, sample in enumerate(data["samples"]):
            loss, ppl = score_text(model, tokenizer, sample["text"])
            complete = sample["text"].rstrip().endswith((".", "!", "?", '"'))
            candidates.append({
                "source_file": str(path),
                "sample_index": index,
                "seed": data.get("seed"),
                "temperature": data.get("temperature"),
                "prompt": data.get("prompt"),
                "text": sample["text"],
                "gpt2_loss": loss,
                "gpt2_perplexity": ppl,
                "complete_ending": complete,
                "word_count": sample.get("word_count"),
                "distinct_word_ratio": sample.get("distinct_word_ratio"),
                "repeated_bigram_ratio": sample.get("repeated_bigram_ratio"),
            })
    candidates.sort(key=lambda item: (not item["complete_ending"], item["gpt2_perplexity"]))
    result = {
        "scorer": args.model,
        "candidate_count": len(candidates),
        "ranking": "complete endings first, then GPT-2 perplexity",
        "candidates": candidates,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for rank, item in enumerate(candidates[:10], 1):
        print(
            f"{rank}: ppl={item['gpt2_perplexity']:.2f} complete={item['complete_ending']} "
            f"temp={item['temperature']} source={item['source_file']}#{item['sample_index']}"
        )
        print(item["text"])
        print()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
