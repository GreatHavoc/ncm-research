"""Run a small checked general-instruction benchmark through OpenRouter."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import sys
import time
import unicodedata

from openrouter_eval import ModelUnavailableError, RateLimitError, call_model, estimate_cost, model_pricing, requested_models


def words(text):
    return re.findall(r"\b\w+\b", text, flags=re.UNICODE)


def check_answer(item, answer):
    kind = item["check"]
    expected = item["expected"]
    lowered = answer.casefold()
    if kind == "exact":
        normalized = unicodedata.normalize("NFKC", answer).strip().strip(".").casefold()
        return normalized == str(expected).casefold(), "exact answer"
    if kind == "json":
        try:
            value = json.loads(answer)
        except json.JSONDecodeError:
            return False, "invalid JSON"
        passed = all(value.get(key) == target for key, target in expected.items())
        return passed, "JSON values"
    if kind == "steps":
        count = sum(line.strip().startswith("Step") for line in answer.splitlines())
        return count == expected, f"expected {expected} steps, found {count}"
    if kind == "summary":
        passed = len(words(answer)) <= item["max_words"] and all(token in lowered for token in expected)
        return passed, f"summary length {len(words(answer))}, keywords {expected}"
    if kind in {"contains", "email"}:
        return all(token.casefold() in lowered for token in expected), f"missing keywords {expected}"
    if kind == "code":
        return all(token in answer for token in expected), f"missing code {expected}"
    if kind == "constraint":
        forbidden = [token for token in item.get("forbidden", []) if token.casefold() in lowered]
        return len(words(answer)) == expected and not forbidden, f"word count {len(words(answer))}, forbidden {forbidden}"
    if kind == "table":
        return all(token.casefold() in lowered for token in expected), f"missing table values {expected}"
    if kind == "bullets":
        count = sum(line.strip().startswith("- ") for line in answer.splitlines())
        return count == expected, f"expected {expected} bullets, found {count}"
    if kind == "numbered":
        count = sum(re.match(r"^\d+\.", line.strip()) is not None for line in answer.splitlines())
        return count == expected, f"expected {expected} numbered lines, found {count}"
    if kind == "lines":
        count = sum(bool(line.strip()) for line in answer.splitlines())
        return count == expected, f"expected {expected} non-empty lines, found {count}"
    if kind == "regex":
        return re.search(expected, answer, flags=re.IGNORECASE) is not None, f"pattern {expected}"
    if kind == "csv":
        return all(token.casefold() in lowered for token in expected), f"missing CSV values {expected}"
    raise ValueError(f"unknown check: {kind}")


def run_item(item, args, api_key, pricing):
    attempts = []
    feedback = None
    selected = None
    models = requested_models(args)
    model_index = 0
    fallbacks = []
    for attempt in range(args.max_attempts):
        messages = [{
            "role": "system",
            "content": "Answer accurately and follow every formatting constraint. Return only the requested answer.",
        }, {"role": "user", "content": item["prompt"]}]
        if feedback:
            messages.append({"role": "user", "content": f"Correct the answer. {feedback}"})
        while True:
            try:
                answer, usage = call_model(
                    api_key, models[model_index], messages, args, args.seed + attempt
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
        passed, detail = check_answer(item, answer)
        candidate = {
            "attempt": attempt + 1,
            "model": usage.get("model") or models[model_index],
            "answer": answer,
            "passed": passed,
            "detail": detail,
            "usage": usage,
            "cost": estimate_cost(usage, pricing),
        }
        attempts.append(candidate)
        selected = candidate
        if passed:
            break
        feedback = detail
    return {
        "id": item["id"],
        "category": item["category"],
        "prompt": item["prompt"],
        "answer": selected["answer"],
        "passed": selected["passed"],
        "detail": selected["detail"],
        "attempts": attempts,
        "rate_limit_fallbacks": fallbacks,
        "usage": selected["usage"],
        "cost": selected["cost"],
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("artifacts/general-eval/prompts.json"))
    parser.add_argument("--model", default="openrouter/free")
    parser.add_argument("--fallback-models", default="")
    parser.add_argument("--api-url", default="https://openrouter.ai/api/v1/chat/completions")
    parser.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--no-model-check", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=15)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default="low")
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--http-retries", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("artifacts/general-eval/openrouter-results.json"))
    args = parser.parse_args()
    if min(args.limit, args.max_tokens, args.max_attempts, args.http_retries, args.workers) <= 0:
        parser.error("limits, token count, attempts, retries, and workers must be positive")
    if args.timeout <= 0 or not 0 <= args.temperature <= 2 or not 0 < args.top_p <= 1:
        parser.error("timeout, temperature, or top_p is invalid")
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
    items = json.loads(args.input.read_text(encoding="utf-8"))[:args.limit]
    total_items = len(items)
    started = time.perf_counter()
    outputs = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    progress_path = args.out.with_name(args.out.stem + "-progress.json")
    if args.resume and progress_path.exists():
        outputs = json.loads(progress_path.read_text(encoding="utf-8"))["items"]
        completed = {row["id"] for row in outputs}
        items = [item for item in items if item["id"] not in completed]
        print(f"resuming with {len(outputs)}/{total_items} completed", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_item, item, args, api_key, pricing) for item in items]
        for future in as_completed(futures):
            outputs.append(future.result())
            progress_tmp = progress_path.with_suffix(".tmp")
            progress_tmp.write_text(
                json.dumps({"completed": len(outputs), "items": outputs}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            progress_tmp.replace(progress_path)
            print(f"completed {len(outputs)}/{total_items}", flush=True)
    outputs.sort(key=lambda row: row["id"])
    result = {
        "model": args.model,
        "api_url": args.api_url,
        "models_requested": requested_models(args),
        "models_used": sorted({attempt["model"] for row in outputs for attempt in row["attempts"]}),
        "rate_limit_fallbacks": [fallback for row in outputs for fallback in row["rate_limit_fallbacks"]],
        "sample_count": len(outputs),
        "pass_rate": sum(row["passed"] for row in outputs) / max(len(outputs), 1),
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "seed": args.seed,
            "reasoning_effort": args.reasoning_effort,
            "max_attempts": args.max_attempts,
        },
        "seconds": time.perf_counter() - started,
        "retried_items": sum(len(row["attempts"]) > 1 for row in outputs),
        "prompt_tokens": sum(row["usage"].get("prompt_tokens", 0) for row in outputs),
        "completion_tokens": sum(row["usage"].get("completion_tokens", 0) for row in outputs),
        "cost": sum(row["cost"] for row in outputs),
        "by_category": {
            category: {
                "passed": sum(row["passed"] for row in outputs if row["category"] == category),
                "total": sum(row["category"] == category for row in outputs),
            }
            for category in sorted({row["category"] for row in outputs})
        },
        "items": outputs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    progress_path.unlink(missing_ok=True)
    print(json.dumps({key: value for key, value in result.items() if key != "items"}, indent=2))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
