"""Evaluate Stanford's released WMT14 NCM checkpoint on CPU with SacreBLEU."""

import argparse
import json
import pickle
from pathlib import Path
import random
import sys
import time

import sacrebleu
import torch

from official_cpu import decode_row, load_checkpoint


def source_ids(tokenizer, item):
    if isinstance(item, str):
        if hasattr(tokenizer.pre_tokenizer, "hf_tokenizer"):
            return tokenizer.pre_tokenizer.hf_tokenizer.encode(
                item, add_special_tokens=False
            )
        return tokenizer.pre_tokenizer.encode(item)
    return list(item)


def evaluate(args):
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    torch.manual_seed(args.seed)
    tokenizer, model, _, config, picker = load_checkpoint(
        Path(args.repo), Path(args.checkpoint_dir), device, args.threads
    )
    with Path(args.sources).open("rb") as stream:
        sources = pickle.load(stream)
    with Path(args.references).open("rb") as stream:
        references = pickle.load(stream)
    if len(sources) != len(references):
        raise ValueError("source and reference counts differ")
    indices = random.Random(args.seed).sample(range(len(sources)), args.limit)
    rows = []
    started = time.perf_counter()
    for start in range(0, len(indices), args.batch_size):
        selected = indices[start:start + args.batch_size]
        prefixes = []
        for index in selected:
            ids = source_ids(tokenizer, sources[index])
            prefix = ids[:model.prefix_len]
            prefix += [tokenizer.pre_tokenizer.pad_token_id] * (model.prefix_len - len(prefix))
            prefixes.append(prefix)
        prefix_tensor = torch.tensor(prefixes, dtype=torch.long, device=device)
        _, latent = model.generate(
            None,
            prefix_tensor,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=float(config.generation.get("top_p", 1.0)),
            use_kv_cache=True,
            soft_decisions=bool(config.generation.get("soft_decisions", False)),
            soft_temperature=float(config.generation.get("soft_temperature", 1.0)),
            return_latent=True,
        )
        with torch.no_grad():
            tokens = picker(tokenizer.vqvae.decoder(latent))
        for row, index in enumerate(selected):
            reference = references[index]
            if not isinstance(reference, str):
                reference = tokenizer.pre_tokenizer.decode(reference)
            hypothesis = decode_row(tokenizer, tokens[row], cut_at_eos=True)
            rows.append({
                "dataset_index": index,
                "source_ids": source_ids(tokenizer, sources[index]),
                "source": tokenizer.pre_tokenizer.decode(
                    source_ids(tokenizer, sources[index]), skip_special_tokens=True
                ),
                "reference": reference,
                "hypothesis": hypothesis,
                "token_ids": tokens[row].tolist(),
            })
        print(f"translated {min(start + args.batch_size, len(indices))}/{len(indices)}", flush=True)
    elapsed = time.perf_counter() - started
    hypotheses = [row["hypothesis"] for row in rows]
    reference_stream = [row["reference"] for row in rows]
    bleu = sacrebleu.corpus_bleu(hypotheses, [reference_stream])
    chrf = sacrebleu.corpus_chrf(hypotheses, [reference_stream])
    result = {
        "task": "WMT14 German-English",
        "checkpoint": "Stanford Hazy Research released WMT14 NCM",
        "device": str(device),
        "seed": args.seed,
        "sample_count": len(rows),
        "batch_size": args.batch_size,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "soft_decisions": bool(config.generation.get("soft_decisions", False)),
        "generator_parameters": sum(p.numel() for p in model.parameters()),
        "tokenizer_parameters": sum(p.numel() for p in tokenizer.vqvae.parameters()),
        "generation_seconds": elapsed,
        "bleu": bleu.score,
        "bleu_summary": bleu.format(),
        "bleu_counts": list(bleu.counts),
        "bleu_totals": list(bleu.totals),
        "chrf": chrf.score,
        "samples": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "samples"}, indent=2))
    for row in rows[:10]:
        print(f"\nsource: {row['source']}\nreference: {row['reference']}\nhypothesis: {row['hypothesis']}")
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="vendor/ncm")
    parser.add_argument("--checkpoint-dir", default="artifacts/wmt14")
    parser.add_argument("--sources", type=Path, default=Path("artifacts/wmt14/sources.pickle"))
    parser.add_argument("--references", type=Path, default=Path("artifacts/wmt14/reference_translations.pickle"))
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("artifacts/wmt14/evaluation.json"))
    args = parser.parse_args()
    if args.limit <= 0 or args.batch_size <= 0 or args.threads <= 0:
        parser.error("limit, batch size, and threads must be positive")
    if args.temperature <= 0 or args.top_k <= 0:
        parser.error("temperature and top-k must be positive")
    return args


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    evaluate(parse_args())
