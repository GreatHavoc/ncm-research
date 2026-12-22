"""Evaluate OpenRouter chat models on aligned WMT14 samples with quality gates."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

import sacrebleu

from consistency import adjacent_duplicates, numeric_consistency


API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS_URL = "https://openrouter.ai/api/v1/models"


class RateLimitError(RuntimeError):
    pass


class ModelUnavailableError(RuntimeError):
    pass


def build_messages(source, feedback=None):
    messages = [
        {
            "role": "system",
            "content": (
                "Translate the user's German text into English. Preserve names, "
                "numbers, dates, negation, and meaning. Output only the translation."
            ),
        },
        {"role": "user", "content": source},
    ]
    if feedback:
        messages.append({
            "role": "user",
            "content": f"Correct the previous translation. Issues: {feedback}. Return only the corrected translation.",
        })
    return messages


def quality_issues(source, hypothesis):
    issues = []
    if not hypothesis.strip():
        issues.append("empty output")
    if hypothesis.strip().startswith("```"):
        issues.append("markdown fence")
    if not numeric_consistency(source, hypothesis)["consistent"]:
        issues.append("numeric mismatch")
    if adjacent_duplicates(hypothesis):
        issues.append("adjacent duplication")
    return issues


def estimate_cost(usage, pricing):
    if usage.get("cost") is not None:
        return float(usage["cost"])
    prompt = int(usage.get("prompt_tokens", 0))
    completion = int(usage.get("completion_tokens", 0))
    return (
        prompt * float(pricing.get("prompt", 0))
        + completion * float(pricing.get("completion", 0))
    )


def model_pricing(api_key, model):
    request = urllib.request.Request(
        MODELS_URL, headers={"Authorization": f"Bearer {api_key}"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.load(response)
    for item in payload["data"]:
        if item["id"] == model:
            return item.get("pricing", {})
    raise ValueError(f"model not found: {model}")


def call_model(api_key, model, messages, args, seed):
    payload = {
        "model": model,
        "messages": messages,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": seed,
        "max_tokens": args.max_tokens,
        "stream": False,
    }
    if args.reasoning_effort:
        payload["reasoning"] = {"effort": args.reasoning_effort}
    body = json.dumps(payload).encode("utf-8")
    last_error = None
    for attempt in range(args.http_retries):
        request = urllib.request.Request(
            args.api_url,
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=args.timeout) as response:
                result = json.load(response)
            choice = result["choices"][0]
            content = choice["message"].get("content") or ""
            usage = dict(result.get("usage", {}))
            usage["finish_reason"] = choice.get("finish_reason")
            usage["model"] = result.get("model")
            usage["provider"] = result.get("provider")
            return content.strip(), usage
        except urllib.error.HTTPError as error:
            last_error = f"HTTP {error.code}"
            if error.code == 429:
                reset = error.headers.get("X-RateLimit-Reset")
                if (
                    not getattr(args, "fallback_models", "")
                    and getattr(args, "rate_limit_wait", 0) > 0
                    and attempt + 1 < args.http_retries
                ):
                    time.sleep(args.rate_limit_wait * (2 ** attempt))
                    continue
                raise RateLimitError(
                    f"HTTP 429 rate limit; reset timestamp {reset}"
                ) from error
            if error.code in {400, 404}:
                raise ModelUnavailableError(f"HTTP {error.code} for model {model}") from error
            if error.code not in {500, 502, 503, 504} or attempt + 1 == args.http_retries:
                break
        except (OSError, json.JSONDecodeError) as error:  # OSError covers URLError, timeouts, and connection resets
            last_error = type(error).__name__
            if attempt + 1 == args.http_retries:
                break
        time.sleep(2 ** attempt)
    raise ModelUnavailableError(f"API request failed: {last_error}")


def requested_models(args):
    models = [args.model]
    models.extend(
        item.strip() for item in args.fallback_models.split(",")
        if item.strip() and item.strip() not in models
    )
    return models


def translate_row(row, args, api_key, pricing):
    candidates = []
    feedback = None
    selected = None
    models = requested_models(args)
    model_index = 0
    fallbacks = []
    for attempt in range(args.max_attempts):
        seed = args.seed + int(row["dataset_index"]) + attempt
        while True:
            try:
                hypothesis, usage = call_model(
                    api_key, models[model_index],
                    build_messages(row["source"], feedback), args, seed,
                )
                break
            except (RateLimitError, ModelUnavailableError) as error:
                if model_index + 1 >= len(models):
                    raise
                fallbacks.append({
                    "attempt": attempt + 1,
                    "from_model": models[model_index],
                    "to_model": models[model_index + 1],
                    "error": str(error),
                })
                model_index += 1
        issues = quality_issues(row["source"], hypothesis)
        if getattr(args, "no_numeric_gate", False):
            issues = [issue for issue in issues if issue != "numeric mismatch"]
        if usage.get("finish_reason") == "length":
            issues.append("truncated output")
        candidate = {
            "attempt": attempt + 1,
            "model": usage.get("model") or models[model_index],
            "seed": seed,
            "hypothesis": hypothesis,
            "issues": issues,
            "usage": usage,
            "cost": estimate_cost(usage, pricing),
        }
        candidates.append(candidate)
        selected = candidate
        if not issues:
            break
        feedback = ", ".join(issues)
    return {
        "dataset_index": row["dataset_index"],
        "source": row["source"],
        "reference": row["reference"],
        "hypothesis": selected["hypothesis"],
        "selected_attempt": selected["attempt"],
        "quality_issues": selected["issues"],
        "attempts": candidates,
        "rate_limit_fallbacks": fallbacks,
        "usage": selected["usage"],
        "cost": selected["cost"],
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("artifacts/wmt14/evaluation-500.json"))
    parser.add_argument("--model", default="google/gemma-4-31b-it:free")
    parser.add_argument("--fallback-models", default="")
    parser.add_argument("--api-url", default=API_URL)
    parser.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--no-model-check", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-numeric-gate", action="store_true")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high"])
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--http-retries", type=int, default=4)
    parser.add_argument("--rate-limit-wait", type=int, default=0)
    parser.add_argument("--request-delay", type=float, default=0)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("artifacts/wmt14/openrouter-smoke.json"))
    args = parser.parse_args()
    if min(args.limit, args.max_tokens, args.max_attempts, args.http_retries, args.workers) <= 0:
        parser.error("limits, token count, attempts, retries, and workers must be positive")
    if args.timeout <= 0 or args.rate_limit_wait < 0 or args.request_delay < 0:
        parser.error("timeout, rate-limit wait, or request delay is invalid")
    if not 0 <= args.temperature <= 2 or not 0 < args.top_p <= 1:
        parser.error("temperature or top_p is invalid")
    return args


def main():
    args = parse_args()
    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise RuntimeError(f"{args.api_key_env} is not set")
    pricing = (
        {"prompt": "0", "completion": "0"}
        if args.no_model_check else model_pricing(api_key, args.model)
    )
    data = json.loads(args.input.read_text(encoding="utf-8"))
    rows = data["samples"][:args.limit]
    total_rows = len(rows)
    started = time.perf_counter()
    outputs = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    progress_path = args.out.with_name(args.out.stem + "-progress.json")
    if args.resume and progress_path.exists():
        outputs = json.loads(progress_path.read_text(encoding="utf-8"))["samples"]
        completed = {row["dataset_index"] for row in outputs}
        rows = [row for row in rows if row["dataset_index"] not in completed]
        print(f"resuming with {len(outputs)}/{total_rows} completed", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(translate_row, row, args, api_key, pricing): row
            for row in rows
        }
        for future in as_completed(futures):
            outputs.append(future.result())
            progress_tmp = progress_path.with_suffix(".tmp")
            progress_tmp.write_text(
                json.dumps({"completed": len(outputs), "samples": outputs}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            progress_tmp.replace(progress_path)
            print(f"completed {len(outputs)}/{total_rows}", flush=True)
            if args.request_delay:
                time.sleep(args.request_delay)
    outputs.sort(key=lambda row: row["dataset_index"])
    hypotheses = [row["hypothesis"] for row in outputs]
    references = [row["reference"] for row in outputs]
    numeric_rows = [row for row in outputs if numeric_consistency(row["source"], "")["source_numbers"]]
    result = {
        "model": args.model,
        "api_url": args.api_url,
        "models_requested": requested_models(args),
        "models_used": sorted({attempt["model"] for row in outputs for attempt in row["attempts"]}),
        "rate_limit_fallbacks": [fallback for row in outputs for fallback in row["rate_limit_fallbacks"]],
        "sample_count": len(outputs),
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "seed": args.seed,
            "reasoning_effort": args.reasoning_effort,
            "max_attempts": args.max_attempts,
        },
        "seconds": time.perf_counter() - started,
        "bleu": sacrebleu.corpus_bleu(hypotheses, [references]).score,
        "chrf": sacrebleu.corpus_chrf(hypotheses, [references]).score,
        "numeric_consistency": (
            sum(not row["quality_issues"] or "numeric mismatch" not in row["quality_issues"] for row in numeric_rows)
            / max(len(numeric_rows), 1)
        ),
        "numeric_sentences": len(numeric_rows),
        "adjacent_duplication_rate": sum(bool(adjacent_duplicates(row["hypothesis"])) for row in outputs) / max(len(outputs), 1),
        "retried_samples": sum(len(row["attempts"]) > 1 for row in outputs),
        "prompt_tokens": sum(row["usage"].get("prompt_tokens", 0) for row in outputs),
        "completion_tokens": sum(row["usage"].get("completion_tokens", 0) for row in outputs),
        "cost": sum(row["cost"] for row in outputs),
        "pricing": pricing,
        "samples": outputs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    progress_path.unlink(missing_ok=True)
    print(json.dumps({key: value for key, value in result.items() if key != "samples"}, indent=2))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
