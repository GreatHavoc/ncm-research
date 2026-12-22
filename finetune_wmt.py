"""Fine-tune the released WMT14 NCM generator with consistency-weighted token loss."""

import argparse
import json
from pathlib import Path
import pickle
import random
import shutil
import sys
import time

import pyarrow.parquet as pq
import sacrebleu
import torch
from omegaconf import OmegaConf
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from evaluate_wmt import decode_row, source_ids
from official_cpu import load_checkpoint


def token_consistency_weights(tokens, pad_token_id):
    weights = []
    for token in tokens:
        if token == pad_token_id:
            weights.append(0.0)
        elif any(character.isdigit() for character in token):
            weights.append(5.0)
        elif token and token[0].isupper() and any(character.isalpha() for character in token):
            weights.append(4.0)
        else:
            weights.append(1.0)
    return torch.tensor(weights, dtype=torch.float)


def adjacent_repetition_loss(logits, valid):
    if valid.ndim == 1:
        valid = valid.unsqueeze(0)
    probabilities = logits.float().softmax(-1)
    pair_valid = valid[:, 1:] & valid[:, :-1]
    if not pair_valid.any():
        return logits.sum() * 0.0
    overlap = (probabilities[:, 1:] * probabilities[:, :-1]).sum(-1)
    return overlap[pair_valid].mean()


def run_block(block, x, use_checkpoint, **kwargs):
    if use_checkpoint and torch.is_grad_enabled():
        return checkpoint(block, x, use_reentrant=False, **kwargs)
    return block(x, **kwargs)


def teacher_forced_forward(model, tokenizer, prefix_ids, target_ids, use_checkpoint=True):
    vq = tokenizer.vqvae.vq
    device = prefix_ids.device
    batch, target_length = target_ids.shape
    prefix_length = model.prefix_len
    pad_id = tokenizer.pre_tokenizer.pad_token_id

    with torch.no_grad():
        indices = tokenizer.vqvae.encode(target_ids)
        codes = []
        offset = 0
        for length in model.levels:
            codes.append(indices[:, offset:offset + length])
            offset += length

    z_prefix = tokenizer.vqvae.encoder.wte(prefix_ids)[:, :prefix_length]
    prefix_emb = model.transformer.wte(z_prefix)
    pad_mask = prefix_ids == pad_id
    pad_bias = torch.zeros(batch, 1, 1, prefix_length, device=device)
    pad_bias.masked_fill_(pad_mask[:, None, None, :], float("-inf"))
    prefix_mask = torch.zeros(1, 1, prefix_length, prefix_length, device=device) + pad_bias
    rope_prefix = (model.rope_cos_gen_0, model.rope_sin_gen_0)

    prefix_kv = []
    hidden = prefix_emb
    for block in model.transformer.blocks:
        hidden, new_kv = run_block(
            block, hidden, use_checkpoint, attn_mask=prefix_mask,
            rope_cos_sin=rope_prefix, return_kv=True,
        )
        prefix_kv.append(new_kv)

    logits = [model.lm_head_l0(model._level0_slice(model.transformer.ln_f(hidden), pad_mask))]
    latent = torch.zeros(
        batch, model.levels[-1], tokenizer.vqvae.embed_dim,
        device=device, dtype=hidden.dtype,
    )
    level_position = model.transformer.wle(model.lvl_1L)
    level_accum = 0
    for level_index in range(len(model.levels) - 1):
        current_codes = codes[level_index]
        code_embedding = vq.embeddings[level_index](current_codes)
        latent, condition = vq.get_next_autoregressive_input(
            level_index, latent, code_embedding
        )
        next_length = model.levels[level_index + 1]
        condition = model.transformer.wte(condition) + level_position[
            :, level_accum:level_accum + next_length
        ]
        level_accum += next_length
        level_mask = torch.zeros(
            1, 1, next_length, prefix_length + next_length, device=device
        ) + F.pad(pad_bias, (0, next_length))
        rope_level = (
            getattr(model, f"rope_cos_gen_{level_index}"),
            getattr(model, f"rope_sin_gen_{level_index}"),
        )
        for block, past_kv in zip(model.transformer.blocks, prefix_kv):
            condition = run_block(
                block, condition, use_checkpoint, attn_mask=level_mask,
                rope_cos_sin=rope_level, past_kv=past_kv,
            )
        logits.append(model.lm_heads[level_index](model.transformer.ln_f(condition)))

    soft_latent = torch.zeros_like(latent)
    for level_index, level_logits in enumerate(logits):
        probabilities = level_logits.float().softmax(-1)
        embedding = probabilities @ vq.embeddings[level_index].weight.float()
        if level_index != len(model.levels) - 1:
            contribution = vq._up_to_full(
                embedding.to(soft_latent.dtype), level_index, model.levels[-1]
            )
        else:
            contribution = embedding.to(soft_latent.dtype)
        soft_latent = soft_latent + vq._apply_quant_resi(contribution, level_index)
    return logits, codes, soft_latent


def encode_pair(tokenizer, source, reference, prefix_length, target_length):
    source_ids = tokenizer.pre_tokenizer.encode(source)
    target_ids = tokenizer.pre_tokenizer.encode(reference)
    prefix = source_ids[:prefix_length]
    prefix += [tokenizer.pre_tokenizer.pad_token_id] * (prefix_length - len(prefix))
    target = target_ids[:target_length]
    target += [tokenizer.pre_tokenizer.pad_token_id] * (target_length - len(target))
    return (
        torch.tensor([prefix], dtype=torch.long),
        torch.tensor([target], dtype=torch.long),
    )


def prepare_output(output_dir, checkpoint_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(checkpoint_dir / "tokenizer.pt", output_dir / "tokenizer.pt")
    config = OmegaConf.load(checkpoint_dir / "config.yaml")
    config.tokenizer.vqvae.checkpoint_path = str(
        (output_dir / "tokenizer.pt").resolve()
    )
    OmegaConf.save(config, output_dir / "config.yaml")


def load_validation(args):
    with args.validation_sources.open("rb") as stream:
        sources = pickle.load(stream)
    with args.validation_references.open("rb") as stream:
        references = pickle.load(stream)
    if len(sources) != len(references):
        raise ValueError("validation source and reference counts differ")
    if args.validation_limit > len(sources):
        raise ValueError("validation limit exceeds the validation set")
    return sources, references


def validate(model, tokenizer, picker, sources, references, config, args):
    indices = random.Random(args.seed).sample(
        range(len(sources)), args.validation_limit
    )
    rows = []
    started = time.perf_counter()
    model.eval()
    try:
        with torch.inference_mode():
            for start in range(0, len(indices), args.eval_batch_size):
                selected = indices[start:start + args.eval_batch_size]
                prefixes = []
                for index in selected:
                    ids = source_ids(tokenizer, sources[index])
                    prefix = ids[:model.prefix_len]
                    prefix += [
                        tokenizer.pre_tokenizer.pad_token_id
                    ] * (model.prefix_len - len(prefix))
                    prefixes.append(prefix)
                prefix_tensor = torch.tensor(
                    prefixes, dtype=torch.long, device=model.transformer.wte.weight.device
                )
                _, latent = model.generate(
                    None,
                    prefix_tensor,
                    temperature=1.0,
                    top_k=1,
                    top_p=float(config.generation.get("top_p", 1.0)),
                    use_kv_cache=True,
                    soft_decisions=bool(config.generation.get("soft_decisions", False)),
                    soft_temperature=float(config.generation.get("soft_temperature", 1.0)),
                    return_latent=True,
                )
                tokens = picker(tokenizer.vqvae.decoder(latent))
                for row, index in enumerate(selected):
                    reference = references[index]
                    if not isinstance(reference, str):
                        reference = tokenizer.pre_tokenizer.decode(reference)
                    rows.append({
                        "dataset_index": index,
                        "source": tokenizer.pre_tokenizer.decode(
                            source_ids(tokenizer, sources[index]),
                            skip_special_tokens=True,
                        ),
                        "reference": reference,
                        "hypothesis": decode_row(tokenizer, tokens[row], cut_at_eos=True),
                    })
    finally:
        model.train()
    hypotheses = [row["hypothesis"] for row in rows]
    reference_stream = [row["reference"] for row in rows]
    return {
        "task": "WMT14 training-shard validation",
        "device": "cuda",
        "seed": args.seed,
        "sample_count": len(rows),
        "batch_size": args.eval_batch_size,
        "generation_seconds": time.perf_counter() - started,
        "bleu": sacrebleu.corpus_bleu(hypotheses, [reference_stream]).score,
        "chrf": sacrebleu.corpus_chrf(hypotheses, [reference_stream]).score,
        "samples": rows,
    }


def metric_summary(result):
    return {key: value for key, value in result.items() if key != "samples"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, default=Path("artifacts/wmt14/train-00000-of-00003.parquet"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("artifacts/wmt14"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/wmt14-finetuned"))
    parser.add_argument("--rows", type=int, default=2000)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--token-loss-weight", type=float, default=2.0)
    parser.add_argument("--repetition-loss-weight", type=float, default=0.2)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--validation-sources", type=Path)
    parser.add_argument("--validation-references", type=Path)
    parser.add_argument("--validation-limit", type=int, default=500)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-gradient-checkpoint", action="store_true")
    args = parser.parse_args()
    if min(args.rows, args.steps, args.eval_every) <= 0 or args.lr <= 0:
        parser.error("rows, steps, eval interval, and lr are invalid")
    if args.token_loss_weight < 0 or args.repetition_loss_weight < 0:
        parser.error("loss weights must be non-negative")
    if args.validation_limit <= 0 or args.eval_batch_size <= 0:
        parser.error("validation limit and eval batch size must be positive")
    if bool(args.validation_sources) != bool(args.validation_references):
        parser.error("validation sources and references must be provided together")
    if args.validation_sources and not (
        args.validation_sources.is_file() and args.validation_references.is_file()
    ):
        parser.error("validation files do not exist")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the larger NCM fine-tune")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")
    tokenizer, model, _, config, picker = load_checkpoint(
        Path("vendor/ncm"), args.checkpoint_dir, device, 8
    )
    tokenizer.vqvae.eval()
    for parameter in tokenizer.vqvae.parameters():
        parameter.requires_grad_(False)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    table = pq.read_table(args.train_data)
    if args.rows > table.num_rows:
        raise ValueError("rows exceeds the training shard")
    selected = random.Random(args.seed).sample(range(table.num_rows), args.rows)
    records = table.take(selected).to_pylist()
    target_length = tokenizer.vqvae.context_length
    history = []
    validation_history = []
    validation_baseline = None
    validation_sources = None
    validation_references = None
    best_step = 0
    best_metrics = None
    best_chrf = float("-inf")
    if args.validation_sources:
        prepare_output(args.output_dir, args.checkpoint_dir)
        validation_sources, validation_references = load_validation(args)
        validation_baseline = validate(
            model, tokenizer, picker, validation_sources,
            validation_references, config, args,
        )
        (args.output_dir / "validation-baseline.json").write_text(
            json.dumps(validation_baseline, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        best_metrics = metric_summary(validation_baseline)
        best_chrf = validation_baseline["chrf"]
        print(json.dumps({
            "validation_baseline": metric_summary(validation_baseline)
        }), flush=True)
    started = time.perf_counter()
    for step in range(1, args.steps + 1):
        record = records[(step - 1) % len(records)]
        translation = record["translation"]
        prefix_ids, target_ids = encode_pair(
            tokenizer, translation["de"], translation["en"],
            model.prefix_len, target_length,
        )
        prefix_ids = prefix_ids.to(device)
        target_ids = target_ids.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            code_logits, code_targets, latent = teacher_forced_forward(
                model, tokenizer, prefix_ids, target_ids,
                use_checkpoint=not args.no_gradient_checkpoint,
            )
            code_loss = sum(
                F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))
                * target.shape[1]
                for logits, target in zip(code_logits, code_targets)
            ) / sum(target.numel() for target in code_targets)
            decoder_logits = tokenizer.vqvae.decoder(latent)
            token_losses = F.cross_entropy(
                decoder_logits.float().reshape(-1, decoder_logits.shape[-1]),
                target_ids.reshape(-1), reduction="none",
            )
            tokens = tokenizer.pre_tokenizer.hf_tokenizer.convert_ids_to_tokens(
                target_ids[0].tolist()
            )
            pad_token = tokenizer.pre_tokenizer.hf_tokenizer.convert_ids_to_tokens(
                tokenizer.pre_tokenizer.pad_token_id
            )
            weights = token_consistency_weights(tokens, pad_token).to(device)
            token_loss = (token_losses * weights).sum() / weights.sum().clamp_min(1)
            repetition_loss = adjacent_repetition_loss(decoder_logits, weights > 0)
            loss = (
                code_loss
                + args.token_loss_weight * token_loss
                + args.repetition_loss_weight * repetition_loss
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        row = {
            "step": step,
            "loss": loss.item(),
            "code_loss": code_loss.item(),
            "token_loss": token_loss.item(),
            "repetition_loss": repetition_loss.item(),
            "gpu_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if args.validation_sources and (
            step % args.eval_every == 0 or step == args.steps
        ):
            validation = validate(
                model, tokenizer, picker, validation_sources,
                validation_references, config, args,
            )
            summary = metric_summary(validation)
            validation_history.append({"step": step, **summary})
            print(json.dumps({"validation": summary}), flush=True)
            if validation["chrf"] > best_chrf:
                best_chrf = validation["chrf"]
                best_step = step
                best_metrics = summary
                torch.save(
                    {"model": model.state_dict()},
                    args.output_dir / "generator-best.pt",
                )
                (args.output_dir / "validation-best.json").write_text(
                    json.dumps(validation, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
            (args.output_dir / "training-progress.json").write_text(
                json.dumps({
                    "status": "running",
                    "args": vars(args),
                    "history": history,
                    "validation_baseline": metric_summary(validation_baseline),
                    "validation_history": validation_history,
                    "best_step": best_step,
                    "best_metrics": best_metrics,
                    "seconds": time.perf_counter() - started,
                }, indent=2, default=str),
                encoding="utf-8",
            )
        torch.cuda.reset_peak_memory_stats()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.validation_sources:
        if best_step == 0:
            shutil.copy2(
                args.checkpoint_dir / "generator.pt",
                args.output_dir / "generator.pt",
            )
            shutil.copy2(
                args.output_dir / "validation-baseline.json",
                args.output_dir / "validation.json",
            )
        else:
            (args.output_dir / "generator-best.pt").replace(
                args.output_dir / "generator.pt"
            )
            (args.output_dir / "validation-best.json").replace(
                args.output_dir / "validation.json"
            )
        (args.output_dir / "generator-best.pt").unlink(missing_ok=True)
        (args.output_dir / "validation-best.json").unlink(missing_ok=True)
        (args.output_dir / "training-progress.json").unlink(missing_ok=True)
    else:
        torch.save({"model": model.state_dict()}, args.output_dir / "generator.pt")
        prepare_output(args.output_dir, args.checkpoint_dir)
    (args.output_dir / "training.json").write_text(json.dumps({
        "args": vars(args),
        "history": history,
        "validation_baseline": (
            metric_summary(validation_baseline) if validation_baseline else None
        ),
        "validation_history": validation_history,
        "best_step": best_step if args.validation_sources else None,
        "best_metrics": best_metrics if args.validation_sources else None,
        "seconds": time.perf_counter() - started,
    }, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
