import unittest

from nim_mmlu_pro import build_messages, parse_answer


class MMLUProTests(unittest.TestCase):
    def test_parse_answer_formats(self):
        self.assertEqual(parse_answer("B", 10), "B")
        self.assertEqual(parse_answer("The answer is C.", 10), "C")
        self.assertEqual(parse_answer("Option: D", 4), "D")
        self.assertIsNone(parse_answer("No clear answer", 10))

    def test_parse_rejects_out_of_range_letter(self):
        self.assertIsNone(parse_answer("J", 4))

    def test_prompt_contains_all_options(self):
        question = {"question": "Pick one.", "options": [{"letter": "A", "text": "one"}, {"letter": "B", "text": "two"}]}
        content = build_messages(question)[-1]["content"]
        self.assertIn("A. one", content)
        self.assertIn("B. two", content)


if __name__ == "__main__":
    unittest.main()
