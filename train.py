"""Train the small NCM on a character-level slice of Alice in Wonderland."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import time
import urllib.request

import torch
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_

from ncm import Generator, NCMConfig, Tokenizer, parameter_count


DATA_URL = "https://raw.githubusercontent.com/GITenberg/Alice-s-Adventures-in-Wonderland_11/master/11-0.txt"


def learning_rate_multiplier(step, total_steps, warmup_steps=100):
    warmup_steps = min(warmup_steps, total_steps)
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return 0.1 + 0.45 * (1 + math.cos(math.pi * progress))


def load_text(path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {DATA_URL}")
        urllib.request.urlretrieve(DATA_URL, path)
    raw = path.read_text(encoding="utf-8-sig")
    start = re.search(r"\*\*\* START OF .*? \*\*\*", raw)
    end = re.search(r"\*\*\* END OF .*? \*\*\*", raw)
    if start and end:
        raw = raw[start.end():end.start()]
    raw = raw.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", raw.lower()).strip()


def make_batch(data, batch_size, length, generator=None):
    starts = torch.randint(
        0, data.numel() - length + 1, (batch_size,), generator=generator
    )
    offsets = torch.arange(length)
    return data[starts[:, None] + offsets]


@torch.no_grad()
def evaluate_tokenizer(model, data, batches=8, batch_size=64):
    model.eval()
    ce_sum, exact_sum, count = 0.0, 0, 0
    used = [set() for _ in model.levels]
    level_correct = [0] * len(model.levels)
    level_total = [0] * len(model.levels)
    rng = torch.Generator(device=data.device)
    rng.manual_seed(123)
    for _ in range(batches):
        ids = make_batch(data, batch_size, model.config.seq_len, generator=rng)
        ce, _, logits, codes = model(ids)
        prediction = logits.argmax(-1)
        ce_sum += ce.item() * ids.shape[0]
        exact_sum += (prediction == ids).all(1).sum().item()
        count += ids.shape[0]
        for k, code in enumerate(codes):
            used[k].update(code.flatten().tolist())
        _, partials, _ = model.vq.quantize(model.latent(ids))
        for k, partial in enumerate(partials):
            hits = (model.decoder(partial).argmax(-1) == ids).sum().item()
            level_correct[k] += hits
            level_total[k] += ids.numel()
    return {
        "loss": ce_sum / count,
        "exact_sequence_accuracy": exact_sum / count,
        "level_reconstruction_accuracy": [
            hits / total for hits, total in zip(level_correct, level_total)
        ],
        "codebook_utilization": [len(values) / model.config.codebook_size for values in used],
    }


@torch.no_grad()
def evaluate_generator(generator, tokenizer, data, batches=4, batch_size=32):
    generator.eval()
    tokenizer.eval()
    loss_sum, correct, total = 0.0, 0, 0
    level_correct = [0] * len(generator.levels)
    level_total = [0] * len(generator.levels)
    rng = torch.Generator(device=data.device)
    rng.manual_seed(123)
    for _ in range(batches):
        ids = make_batch(data, batch_size, tokenizer.config.seq_len, generator=rng)
        conditioning, codes = generator.conditions(tokenizer, ids)
        logits = generator(conditioning)
        loss = generator.loss(logits, codes)
        loss_sum += loss.item() * ids.shape[0]
        for k, (logit, code) in enumerate(zip(logits, codes)):
            hits = (logit.argmax(-1) == code).sum().item()
            level_correct[k] += hits
            level_total[k] += code.numel()
            correct += hits
            total += code.numel()
    return {
        "loss": loss_sum / (batches * batch_size),
        "code_accuracy": correct / total,
        "level_code_accuracy": [hits / size for hits, size in zip(level_correct, level_total)],
    }


@torch.no_grad()
def evaluate_free_generation(
    generator, tokenizer, train_data, val_data, samples=64, seed=1234,
    temperature=0.5, top_k=50,
):
    vocab = tokenizer.token.num_embeddings
    flat_counts = torch.zeros(vocab * vocab, device=train_data.device)
    flat_counts.index_add_(
        0,
        train_data[:-1] * vocab + train_data[1:],
        torch.ones_like(train_data[1:], dtype=torch.float),
    )
    counts = flat_counts.view(vocab, vocab)
    log_probabilities = (counts + 0.1).log()
    log_probabilities -= counts.sum(1, keepdim=True).add(0.1 * counts.shape[1]).log()
    cuda_devices = list(range(torch.cuda.device_count())) if train_data.is_cuda else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        tokens, _, _ = generator.generate(
            tokenizer, batch=samples, temperature=temperature, top_k=top_k
        )
    if tokens.shape[1] < 2 or val_data.numel() < 2:
        return {
            "bigram_nll": None,
            "validation_bigram_nll": None,
            "distinct_2": None,
            "samples": samples,
            "seed": seed,
            "temperature": temperature,
            "top_k": top_k,
            "note": "Bigram metrics need at least two positions.",
        }
    generated_nll = F.nll_loss(
        log_probabilities[tokens[:, :-1].reshape(-1)], tokens[:, 1:].reshape(-1)
    ).item()
    validation_nll = F.nll_loss(
        log_probabilities[val_data[:-1]], val_data[1:]
    ).item()
    sequences = tokens.tolist()
    bigrams = [pair for sequence in sequences for pair in zip(sequence, sequence[1:])]
    return {
        "bigram_nll": generated_nll,
        "validation_bigram_nll": validation_nll,
        "distinct_2": len(set(bigrams)) / len(bigrams),
        "samples": samples,
        "seed": seed,
        "temperature": temperature,
        "top_k": top_k,
        "note": "Character bigram scores are an intrinsic proxy, not the paper's GPT-2 generative perplexity.",
    }


def decode(ids, chars):
    return "".join(chars[index] for index in ids.flatten().tolist())


def make_samples(generator, tokenizer, chars, count=2):
    samples = []
    for temperature, top_k in ((0.0, 0), (0.5, 50)):
        tokens, _, trajectory = generator.generate(
            tokenizer, batch=count, temperature=temperature, top_k=top_k, trajectory=True
        )
        for row in range(count):
            samples.append({
                "temperature": temperature,
                "top_k": top_k,
                "text": decode(tokens[row], chars),
                "trajectory": [decode(step[row], chars) for step in trajectory],
            })
    return samples


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    text = load_text(args.data)
    chars = sorted(set(text))
    char_to_id = {char: index for index, char in enumerate(chars)}
    encoded = torch.tensor([char_to_id[char] for char in text], dtype=torch.long)
    split = int(len(encoded) * 0.95)
    train_data, val_data = encoded[:split], encoded[split:]
    train_data, val_data = train_data.to(device), val_data.to(device)
    config = NCMConfig()
    tokenizer = Tokenizer(len(chars), config).to(device)
    print(f"Device: {device}; characters: {len(text)}; vocabulary: {len(chars)}")
    print(f"Tokenizer parameters: {parameter_count(tokenizer):,}")

    tokenizer_optimizer = torch.optim.AdamW(
        tokenizer.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01
    )
    tokenizer_scheduler = torch.optim.lr_scheduler.LambdaLR(
        tokenizer_optimizer,
        lambda step: learning_rate_multiplier(step, args.tokenizer_steps),
    )
    started = time.perf_counter()
    for step in range(1, args.tokenizer_steps + 1):
        tokenizer.train()
        ids = make_batch(train_data, args.batch_size, config.seq_len)
        ce, vq_loss, _, _ = tokenizer(ids)
        loss = ce + vq_loss
        tokenizer_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        clip_grad_norm_(tokenizer.parameters(), 1.0)
        tokenizer_optimizer.step()
        tokenizer_scheduler.step()
        if step == 1 or step % args.log_every == 0:
            print(f"tokenizer {step:5d} | ce {ce.item():.4f} | vq {vq_loss.item():.4f}")

    tokenizer_metrics = evaluate_tokenizer(tokenizer, val_data)
    print("Tokenizer validation:", json.dumps(tokenizer_metrics))
    tokenizer.eval()
    for parameter in tokenizer.parameters():
        parameter.requires_grad_(False)

    generator = Generator(tokenizer, config).to(device)
    print(f"Generator parameters: {parameter_count(generator):,}")
    print(f"Total parameters: {parameter_count(tokenizer, generator):,}")
    generator_optimizer = torch.optim.AdamW(
        generator.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1
    )
    generator_scheduler = torch.optim.lr_scheduler.LambdaLR(
        generator_optimizer,
        lambda step: learning_rate_multiplier(step, args.generator_steps),
    )
    for step in range(1, args.generator_steps + 1):
        generator.train()
        ids = make_batch(train_data, args.batch_size, config.seq_len)
        conditioning, codes = generator.conditions(tokenizer, ids, corrupt=True)
        logits = generator(conditioning)
        loss = generator.loss(logits, codes)
        generator_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        clip_grad_norm_(generator.parameters(), 1.0)
        generator_optimizer.step()
        generator_scheduler.step()
        if step == 1 or step % args.log_every == 0:
            with torch.no_grad():
                accuracy = sum(
                    (logit.argmax(-1) == code).float().sum() for logit, code in zip(logits, codes)
                ) / sum(code.numel() for code in codes)
            print(f"generator {step:5d} | loss {loss.item():.4f} | code acc {accuracy.item():.4f}")

    generator_metrics = evaluate_generator(generator, tokenizer, val_data)
    print("Generator validation:", json.dumps(generator_metrics))
    free_generation_metrics = evaluate_free_generation(
        generator, tokenizer, train_data, val_data
    )
    print("Free generation:", json.dumps(free_generation_metrics))
    samples = make_samples(generator, tokenizer, chars)
    metrics = {
        "seed": args.seed,
        "device": str(device),
        "corpus": "Alice in Wonderland by Lewis Carroll (Project Gutenberg #11)",
        "corpus_characters": len(text),
        "vocabulary_size": len(chars),
        "config": config.to_dict(),
        "parameters": {
            "tokenizer": parameter_count(tokenizer),
            "generator": parameter_count(generator),
            "total": parameter_count(tokenizer, generator),
        },
        "tokenizer_steps": args.tokenizer_steps,
        "generator_steps": args.generator_steps,
        "tokenizer_validation": tokenizer_metrics,
        "generator_validation": generator_metrics,
        "free_generation": free_generation_metrics,
        "training_seconds": time.perf_counter() - started,
        "samples": samples,
    }
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.save({
        "config": config.to_dict(),
        "chars": chars,
        "tokenizer": tokenizer.state_dict(),
        "generator": generator.state_dict(),
    }, output / "ncm-small.pt")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output / "samples.txt").write_text(
        "\n\n".join(
            f"temperature={sample['temperature']}, top_k={sample['top_k']}\n{sample['text']}\n\n"
            + "\n".join(f"level {k + 1}: {step}" for k, step in enumerate(sample["trajectory"]))
            for sample in samples
        ),
        encoding="utf-8",
    )
    print(f"Saved {output / 'ncm-small.pt'}")
    print(f"Training seconds: {metrics['training_seconds']:.1f}")
    for sample in samples:
        print(f"\ntemperature={sample['temperature']}\n{sample['text']}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/alice.txt")
    parser.add_argument("--output", default="artifacts")
    parser.add_argument("--tokenizer-steps", type=int, default=800)
    parser.add_argument("--generator-steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.tokenizer_steps, args.generator_steps, args.batch_size, args.log_every) <= 0:
        parser.error("steps, batch size, and log interval must be positive")
    if args.threads <= 0:
        parser.error("--threads must be positive")
    return args


if __name__ == "__main__":
    train(parse_args())
