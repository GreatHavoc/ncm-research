import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from openrouter_eval import ModelUnavailableError, RateLimitError, build_messages, call_model, estimate_cost, quality_issues, translate_row


class OpenRouterTests(unittest.TestCase):
    def test_quality_gate_detects_numeric_and_repetition_errors(self):
        issues = quality_issues("Der Wert beträgt 4,9 Millionen.", "The value is 4 million million.")
        self.assertIn("numeric mismatch", issues)
        self.assertIn("adjacent duplication", issues)
        self.assertEqual(quality_issues("Der Wert beträgt 4,9 Millionen.", "The value is 4.9 million."), [])

    def test_retry_prompt_contains_feedback(self):
        messages = build_messages("Guten Tag.", "numeric mismatch")
        self.assertEqual(messages[-1]["role"], "user")
        self.assertIn("numeric mismatch", messages[-1]["content"])

    def test_cost_uses_usage_or_token_pricing(self):
        self.assertEqual(estimate_cost({"cost": 0.25}, {}), 0.25)
        cost = estimate_cost(
            {"prompt_tokens": 1000, "completion_tokens": 500},
            {"prompt": "0.000003", "completion": "0.000015"},
        )
        self.assertAlmostEqual(cost, 0.0105)

    def test_rate_limit_switches_to_fallback_model(self):
        args = SimpleNamespace(
            model="primary",
            fallback_models="backup",
            max_attempts=1,
            seed=42,
        )
        row = {
            "dataset_index": 1,
            "source": "Der Wert beträgt 4,9 Millionen.",
            "reference": "The value is 4.9 million.",
        }
        with patch(
            "openrouter_eval.call_model",
            side_effect=[
                RateLimitError("limited"),
                ("The value is 4.9 million.", {"model": "backup", "finish_reason": "stop"}),
            ],
        ):
            result = translate_row(row, args, "test-key", {})
        self.assertEqual(result["attempts"][0]["model"], "backup")
        self.assertEqual(result["rate_limit_fallbacks"][0]["to_model"], "backup")

    def test_connection_reset_is_retried(self):
        args = SimpleNamespace(
            api_url="https://example.test",
            model="pinned",
            temperature=0.1,
            top_p=0.8,
            max_tokens=16,
            reasoning_effort=None,
            http_retries=2,
            rate_limit_wait=0,
            timeout=5,
            fallback_models="",
        )
        reply = io.BytesIO(json.dumps({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}).encode())
        with patch("openrouter_eval.urllib.request.urlopen", side_effect=[ConnectionResetError("reset"), reply]), patch("openrouter_eval.time.sleep"):
            content, _ = call_model("test-key", "pinned", [], args, 42)
        self.assertEqual(content, "ok")

    def test_missing_model_switches_to_fallback_model(self):
        args = SimpleNamespace(model="primary", fallback_models="backup", max_attempts=1, seed=42)
        row = {"dataset_index": 1, "source": "Hallo.", "reference": "Hello."}
        with patch(
            "openrouter_eval.call_model",
            side_effect=[
                ModelUnavailableError("missing"),
                ("Hello.", {"model": "backup", "finish_reason": "stop"}),
            ],
        ):
            result = translate_row(row, args, "test-key", {})
        self.assertEqual(result["attempts"][0]["model"], "backup")


if __name__ == "__main__":
    unittest.main()
