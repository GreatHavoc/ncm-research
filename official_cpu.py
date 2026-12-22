"""Run Stanford's released NCM checkpoints on CPU."""

import argparse
import json
import pickle
from pathlib import Path
import sys
import time

import torch
from omegaconf import OmegaConf


def load_checkpoint(repo, checkpoint_dir, device, threads):
    sys.path.insert(0, str(repo))
    from models.next_concept import NextConceptTransformer
    from tokenization.vqvae_tokenizer import VQVAETokenizer
    from utils.generation import make_token_picker

    config = OmegaConf.load(checkpoint_dir / "config.yaml")
    official_config = OmegaConf.load(repo / "config" / "eval" / f"{config.task}.yaml")
    config.generation = OmegaConf.merge(official_config.generation, config.generation)
    config.tokenizer.vqvae.checkpoint_path = str(
        checkpoint_dir / config.checkpoints.tokenizer
    )
    if "vocab_file_path" in config.tokenizer.pre_tokenizer:
        config.tokenizer.pre_tokenizer.vocab_file_path = str(
            checkpoint_dir / config.checkpoints.bpe_vocab
        )
        config.tokenizer.pre_tokenizer.merges_file_path = str(
            checkpoint_dir / config.checkpoints.bpe_merges
        )
    tokenizer = VQVAETokenizer.from_config(config.tokenizer)
    tokenizer.vqvae.to(device).eval()
    model = NextConceptTransformer(tokenizer.vqvae, config.model).to(device).eval()
    checkpoint = torch.load(
        checkpoint_dir / config.checkpoints.generator, map_location="cpu", weights_only=True
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    inference = checkpoint.get("inference", {})
    initial_probabilities = None
    if "level0_unigram" in inference:
        initial_probabilities = inference["level0_unigram"].to(device).float()
        initial_probabilities /= initial_probabilities.sum()
    settings = config.generation
    allowance = None
    if settings.get("frequency_allowance"):
        path, _, reference = str(settings.frequency_allowance).partition(":")
        source = checkpoint if path == config.checkpoints.generator else torch.load(
            checkpoint_dir / path, map_location="cpu", weights_only=True
        )
        for key in reference.split("."):
            source = source[key]
        allowance = source.to(device).double()
    adjacency = [float(value) for value in str(settings.adjacency_penalty).split(",")] \
        if settings.get("adjacency_penalty") else None
    picker = make_token_picker(
        float(settings.get("frequency_penalty", 0.0)),
        float(settings.get("frequency_deficit", 0.0)),
        adjacency,
        allowance,
    )
    torch.set_num_threads(threads)
    return tokenizer, model, initial_probabilities, config, picker


def decode_row(tokenizer, ids, cut_at_eos=True):
    ids = ids.tolist()
    if cut_at_eos and tokenizer.pre_tokenizer.eos_token_id in ids:
        ids = ids[:ids.index(tokenizer.pre_tokenizer.eos_token_id)]
    return tokenizer.pre_tokenizer.decode(ids, skip_special_tokens=True)


def generate(args):
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    torch.manual_seed(args.seed)
    tokenizer, model, initial_probabilities, config, picker = load_checkpoint(
        Path(args.repo), Path(args.checkpoint_dir), device, args.threads
    )
    if args.prompt and not 1 <= args.prompt_levels < len(model.levels):
        raise ValueError("prompt-levels must be between 1 and K-1")
    if args.prompt and args.prompt_levels > 1 and model.query_level0:
        raise ValueError("multi-level prompts are not supported by this checkpoint")
    if args.source_file and not (model.query_level0 or model.predict_level0):
        raise ValueError("source-file requires a checkpoint that can predict level zero")
    if args.prompt and args.trajectory:
        raise ValueError("trajectory is not supported with encoded prompt prefixes")
    cut_at_eos = bool(config.generation.get(
        "cut_at_eos", config.eval.metric != "genppl_flm"
    ))
    source_item = None
    reference = None
    if args.source_file:
        if args.prompt:
            raise ValueError("source-file and prompt cannot be combined")
        with Path(args.source_file).open("rb") as stream:
            items = pickle.load(stream)
        if not 0 <= args.source_index < len(items):
            raise ValueError("source index is out of range")
        source_item = items[args.source_index]
        if isinstance(source_item, str):
            if hasattr(tokenizer.pre_tokenizer, "hf_tokenizer"):
                source_ids = tokenizer.pre_tokenizer.hf_tokenizer.encode(
                    source_item, add_special_tokens=False
                )
            else:
                source_ids = tokenizer.pre_tokenizer.encode(source_item)
        else:
            source_ids = list(source_item)
        prefix_ids = source_ids[:model.prefix_len]
        prefix_ids += [tokenizer.pre_tokenizer.pad_token_id] * (
            model.prefix_len - len(prefix_ids)
        )
        prefix = torch.tensor([prefix_ids], dtype=torch.long, device=device)
        prefix = prefix.repeat(args.samples, 1)
        initial_codes = None
        if args.reference_file:
            with Path(args.reference_file).open("rb") as stream:
                references = pickle.load(stream)
            reference = references[args.source_index]
            if not isinstance(reference, str):
                reference = tokenizer.pre_tokenizer.decode(reference)
    else:
        prefix = torch.full(
            (args.samples, model.prefix_len),
            tokenizer.pre_tokenizer.pad_token_id,
            dtype=torch.long,
            device=device,
        )
        prefix[:, 0] = tokenizer.pre_tokenizer.eos_token_id
        if args.prompt:
            prompt_codes = tokenizer.encode(args.prompt)
            if not prompt_codes:
                raise ValueError("prompt did not produce any NCM codes")
            code_count = sum(model.levels[:args.prompt_levels])
            coarse = torch.tensor(
                [prompt_codes[:code_count]], dtype=torch.long, device=device
            )
            initial_codes = coarse.repeat(args.samples, 1)
        else:
            if initial_probabilities is None:
                raise ValueError("this checkpoint requires a source prefix")
            initial_codes = torch.multinomial(
                initial_probabilities, args.samples * model.levels[0]
            ).view(args.samples, model.levels[0])

    started = time.perf_counter()
    _, latent = model.generate(
        initial_codes,
        prefix,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=float(config.generation.get("top_p", 1.0)),
        use_kv_cache=True,
        soft_decisions=bool(config.generation.get("soft_decisions", False)),
        soft_temperature=float(config.generation.get("soft_temperature", 1.0)),
        return_latent=True,
        return_trajectory=args.trajectory,
        start_level=args.prompt_levels - 1 if args.prompt else 0,
    )
    final_latent = latent[:, -1] if args.trajectory else latent
    final_tokens = picker(tokenizer.vqvae.decoder(final_latent))
    elapsed = time.perf_counter() - started

    samples = []
    for row in range(args.samples):
        trajectory = []
        if args.trajectory:
            for level, level_latent in enumerate(latent[row]):
                ids = picker(tokenizer.vqvae.decoder(level_latent.unsqueeze(0)))[0]
                trajectory.append({
                    "level": level + 1,
                    "text": decode_row(tokenizer, ids, cut_at_eos),
                })
        text = decode_row(tokenizer, final_tokens[row], cut_at_eos)
        words = text.split()
        bigrams = list(zip(words, words[1:]))
        samples.append({
            "text": text,
            "token_ids": final_tokens[row].tolist(),
            "word_count": len(words),
            "distinct_word_ratio": len(set(words)) / max(len(words), 1),
            "repeated_bigram_ratio": 1 - len(set(bigrams)) / max(len(bigrams), 1),
            "trajectory": trajectory,
        })

    if reference:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        for sample in samples:
            sample["rouge"] = scorer.score(reference, sample["text"])

    result = {
        "source": f"Stanford Hazy Research released {config.task} NCM checkpoint",
        "device": str(device),
        "seed": args.seed,
        "source_index": args.source_index if args.source_file else None,
        "source_preview": tokenizer.pre_tokenizer.decode(
            prefix_ids, skip_special_tokens=True
        ) if args.source_file else None,
        "reference": reference,
        "prompt": args.prompt,
        "prompt_levels": args.prompt_levels if args.prompt else None,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "cut_at_eos": cut_at_eos,
        "decoding": {
            "frequency_penalty": float(config.generation.get("frequency_penalty", 0.0)),
            "frequency_deficit": float(config.generation.get("frequency_deficit", 0.0)),
            "adjacency_penalty": config.generation.get("adjacency_penalty"),
        },
        "levels": list(model.levels),
        "generator_parameters": sum(p.numel() for p in model.parameters()),
        "tokenizer_parameters": sum(p.numel() for p in tokenizer.vqvae.parameters()),
        "generation_seconds": elapsed,
        "samples": samples,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"device={result['device']} levels={len(result['levels'])} "
        f"generation_seconds={result['generation_seconds']:.2f}"
    )
    for index, sample in enumerate(samples, 1):
        print(f"\n--- sample {index} ---\n{sample['text']}")
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="vendor/ncm")
    parser.add_argument("--checkpoint-dir", default="artifacts/tinystories")
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--prompt", help="optional text encoded as prefix codes")
    parser.add_argument("--prompt-levels", type=int, default=1)
    parser.add_argument("--source-file", type=Path)
    parser.add_argument("--source-index", type=int, default=0)
    parser.add_argument("--reference-file", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--trajectory", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.samples <= 0 or args.threads <= 0 or args.prompt_levels <= 0:
        parser.error("samples, threads, and prompt-levels must be positive")
    if args.temperature <= 0 or args.top_k < 0:
        parser.error("temperature must be positive and top-k non-negative")
    return args


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    generate(parse_args())
