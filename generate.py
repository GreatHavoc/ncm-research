"""Generate text and inspect every coarse-to-fine decoding step."""

import argparse
import math
from pathlib import Path

import torch

from ncm import Generator, NCMConfig, Tokenizer


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = NCMConfig(**checkpoint["config"])
    tokenizer = Tokenizer(len(checkpoint["chars"]), config).to(device)
    generator = Generator(tokenizer, config).to(device)
    tokenizer.load_state_dict(checkpoint["tokenizer"])
    generator.load_state_dict(checkpoint["generator"])
    tokenizer.eval()
    generator.eval()
    return tokenizer, generator, checkpoint["chars"]


def decode(ids, chars):
    return "".join(chars[index] for index in ids.flatten().tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="artifacts/ncm-small.pt")
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trajectory", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.samples <= 0:
        parser.error("--samples must be positive")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and non-negative")
    if args.top_k < 0:
        parser.error("--top-k must be non-negative")

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer, generator, chars = load_model(args.checkpoint, device)
    tokens, _, trajectory = generator.generate(
        tokenizer,
        batch=args.samples,
        temperature=args.temperature,
        top_k=args.top_k,
        trajectory=args.trajectory,
    )
    lines = []
    for row in range(args.samples):
        lines.append(f"sample {row + 1}: {decode(tokens[row], chars)}")
        if args.trajectory:
            lines.extend(
                f"  level {level + 1} ({length} codes): {decode(step[row], chars)}"
                for level, (step, length) in enumerate(zip(trajectory, generator.levels))
            )
    output = "\n".join(lines)
    print(output)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
