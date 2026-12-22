import unittest

from nim_gsm8k import normalize_number, parse_final_answer


class GSM8KTests(unittest.TestCase):
    def test_parse_final_answer_formats(self):
        self.assertEqual(parse_final_answer("Work...\n#### 18"), "18")
        self.assertEqual(parse_final_answer("The final answer is 1,200."), "1200")
        self.assertIsNone(parse_final_answer("No final value"))

    def test_normalize_number(self):
        self.assertEqual(normalize_number("$1,200"), "1200")
        self.assertEqual(normalize_number("7.5"), "7.5")
        self.assertEqual(normalize_number("8.0"), "8")
        self.assertEqual(normalize_number("\\$40,000"), "40000")


if __name__ == "__main__":
    unittest.main()
