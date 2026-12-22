"""Generate an NLLB-200 baseline for the 500 evaluated WMT14 pairs."""

import argparse
import json
from pathlib import Path
import sys
import time

import sacrebleu
import torch
from transformers import AutoModelForSeq2SeqLM, NllbTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ncm-eval", type=Path, default=Path("artifacts/wmt14/evaluation-500.json"))
    parser.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("artifacts/wmt14/nllb-baseline.json"))
    args = parser.parse_args()
    if args.batch_size <= 0 or args.max_new_tokens <= 0 or args.threads <= 0:
        parser.error("batch size, max tokens, and threads must be positive")
    if args.limit is not None and args.limit <= 0:
        parser.error("limit must be positive")

    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    ncm = json.loads(args.ncm_eval.read_text(encoding="utf-8"))
    rows = ncm["samples"][:args.limit] if args.limit else ncm["samples"]
    sources = [row["source"] for row in rows]
    references = [row["reference"] for row in rows]
    tokenizer = NllbTokenizer.from_pretrained(args.model, src_lang="deu_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model).eval()
    target_id = tokenizer.convert_tokens_to_ids("eng_Latn")
    hypotheses = []
    started = time.perf_counter()
    for start in range(0, len(sources), args.batch_size):
        batch = sources[start:start + args.batch_size]
        inputs = tokenizer(
            batch, return_tensors="pt", padding=True, truncation=True
        )
        with torch.no_grad():
            output = model.generate(
                **inputs,
                forced_bos_token_id=target_id,
                max_new_tokens=args.max_new_tokens,
                num_beams=1,
            )
        hypotheses.extend(tokenizer.batch_decode(output, skip_special_tokens=True))
        print(f"translated {min(start + args.batch_size, len(sources))}/{len(sources)}", flush=True)
    elapsed = time.perf_counter() - started
    bleu = sacrebleu.corpus_bleu(hypotheses, [references])
    chrf = sacrebleu.corpus_chrf(hypotheses, [references])
    result = {
        "model": args.model,
        "source_evaluation": str(args.ncm_eval),
        "sample_count": len(rows),
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "generation_seconds": elapsed,
        "bleu": bleu.score,
        "bleu_summary": bleu.format(),
        "chrf": chrf.score,
        "samples": [
            {
                "dataset_index": row["dataset_index"],
                "source": row["source"],
                "reference": row["reference"],
                "hypothesis": hypothesis,
            }
            for row, hypothesis in zip(rows, hypotheses)
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "samples"}, indent=2))
    for row in result["samples"][:5]:
        print(f"\nsource: {row['source']}\nreference: {row['reference']}\nhypothesis: {row['hypothesis']}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
