"""Run a pinned NIM model on a stratified MMLU-Pro sample."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import sys
import time

from openrouter_eval import call_model, estimate_cost


LETTERS = "ABCDEFGHIJ"


def parse_answer(content, option_count):
    text = content.strip().upper()
    if len(text) == 1 and text in LETTERS[:option_count]:
        return text
    match = re.search(r"\b(?:ANSWER|OPTION)\s*[:=]?\s*([A-J])\b", text)
    if match and match.group(1) in LETTERS[:option_count]:
        return match.group(1)
    match = re.search(r"\b([A-J])\b", text)
    if match and match.group(1) in LETTERS[:option_count]:
        return match.group(1)
    return None


def build_messages(question, feedback=None):
    options = "\n".join(f"{item['letter']}. {item['text']}" for item in question["options"])
    messages = [
        {
            "role": "system",
            "content": "Answer multiple-choice questions accurately. Return only the option letter.",
        },
        {
            "role": "user",
            "content": f"{question['question']}\n\n{options}",
        },
    ]
    if feedback:
        messages.append({"role": "user", "content": feedback})
    return messages


def run_question(question, args, api_key, pricing):
    attempts = []
    selected = None
    for attempt in range(args.max_attempts):
        answer, usage = call_model(
            api_key, args.model,
            build_messages(question, None if selected is None else "Return only one option letter."),
            args, args.seed + int(question["question_id"]) + attempt,
        )
        parsed = parse_answer(answer, len(question["options"]))
        candidate = {
            "attempt": attempt + 1,
            "raw_answer": answer,
            "parsed_answer": parsed,
            "usage": usage,
            "cost": estimate_cost(usage, pricing),
        }
        attempts.append(candidate)
        selected = candidate
        if parsed is not None:
            break
    expected = LETTERS[question["answer_index"]]
    return {
        "question_id": question["question_id"],
        "category": question["category"],
        "question": question["question"],
        "options": question["options"],
        "expected_answer": expected,
        "answer": selected["parsed_answer"],
        "correct": selected["parsed_answer"] == expected,
        "attempts": attempts,
        "usage": selected["usage"],
        "cost": selected["cost"],
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("artifacts/benchmarks/mmlu-pro/sample-200.json"))
    parser.add_argument("--model", default="nvidia/nemotron-3-ultra-550b-a55b")
    parser.add_argument("--api-url", default="https://integrate.api.nvidia.com/v1/chat/completions")
    parser.add_argument("--api-key-env", default="NVIDIA_API_KEY")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default="low")
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--http-retries", type=int, default=4)
    parser.add_argument("--rate-limit-wait", type=int, default=60)
    parser.add_argument("--request-delay", type=float, default=5)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("artifacts/benchmarks/mmlu-pro/nemotron-results.json"))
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
    data = json.loads(args.input.read_text(encoding="utf-8"))
    questions = data["questions"][:args.limit]
    total = len(questions)
    outputs = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    progress_path = args.out.with_name(args.out.stem + "-progress.json")
    if args.resume and progress_path.exists():
        outputs = [
            row for row in json.loads(progress_path.read_text(encoding="utf-8"))["questions"]
            if row["answer"] is not None
        ]
        completed = {row["question_id"] for row in outputs}
        questions = [row for row in questions if row["question_id"] not in completed]
        print(f"resuming with {len(outputs)}/{total} completed", flush=True)
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_question, question, args, api_key, {"prompt": "0", "completion": "0"}) for question in questions]
        for future in as_completed(futures):
            outputs.append(future.result())
            progress_tmp = progress_path.with_suffix(".tmp")
            progress_tmp.write_text(json.dumps({"completed": len(outputs), "questions": outputs}, indent=2, ensure_ascii=False), encoding="utf-8")
            progress_tmp.replace(progress_path)
            print(f"completed {len(outputs)}/{total}", flush=True)
            if args.request_delay:
                time.sleep(args.request_delay)
    outputs.sort(key=lambda row: row["question_id"])
    result = {
        "dataset": data["dataset"],
        "split": data["split"],
        "model": args.model,
        "sample_count": len(outputs),
        "accuracy": sum(row["correct"] for row in outputs) / max(len(outputs), 1),
        "invalid_answers": sum(row["answer"] is None for row in outputs),
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "seed": args.seed,
            "reasoning_effort": args.reasoning_effort,
            "max_attempts": args.max_attempts,
        },
        "seconds": time.perf_counter() - started,
        "prompt_tokens": sum(row["usage"].get("prompt_tokens", 0) for row in outputs),
        "completion_tokens": sum(row["usage"].get("completion_tokens", 0) for row in outputs),
        "by_category": {
            category: {
                "correct": sum(row["correct"] for row in outputs if row["category"] == category),
                "total": sum(row["category"] == category for row in outputs),
            }
            for category in sorted({row["category"] for row in outputs})
        },
        "questions": outputs,
    }
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    progress_path.unlink(missing_ok=True)
    print(json.dumps({key: value for key, value in result.items() if key != "questions"}, indent=2))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
