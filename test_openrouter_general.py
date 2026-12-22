import unittest

from openrouter_general import check_answer


class GeneralCheckTests(unittest.TestCase):
    def test_exact_and_json_checks(self):
        self.assertTrue(check_answer({"check": "exact", "expected": "Canberra"}, "Canberra.")[0])
        self.assertTrue(check_answer({"check": "exact", "expected": "H2O"}, "H₂O")[0])
        self.assertFalse(check_answer({"check": "exact", "expected": "Canberra"}, "Sydney")[0])
        item = {"check": "json", "expected": {"name": "Alice", "age": 30}}
        self.assertTrue(check_answer(item, '{"name":"Alice","age":30}')[0])
        self.assertFalse(check_answer(item, "name: Alice")[0])

    def test_step_and_constraint_checks(self):
        steps = {"check": "steps", "expected": 3}
        self.assertTrue(check_answer(steps, "Step 1 boil\nStep 2 steep\nStep 3 serve")[0])
        constraint = {"check": "constraint", "expected": 5, "forbidden": ["very"]}
        self.assertTrue(check_answer(constraint, "The blue ocean waves crash")[0])
        self.assertFalse(check_answer(constraint, "The very blue ocean waves crash")[0])

    def test_email_check_uses_required_keywords(self):
        item = {"check": "email", "expected": ["subject", "thursday", "tuesday"]}
        self.assertTrue(check_answer(item, "Subject: Meeting\nCan we move from Tuesday to Thursday?")[0])
        self.assertFalse(check_answer(item, "Can we meet on Thursday?")[0])

    def test_format_checks(self):
        self.assertTrue(check_answer({"check": "bullets", "expected": 2}, "- one\n- two")[0])
        self.assertTrue(check_answer({"check": "numbered", "expected": 2}, "1. one\n2. two")[0])
        self.assertTrue(check_answer({"check": "lines", "expected": 2}, "one\ntwo")[0])
        self.assertTrue(check_answer({"check": "regex", "expected": r"\bOK\b"}, "Answer: OK")[0])
        self.assertTrue(check_answer({"check": "csv", "expected": ["a", "1", "b", "2"]}, "a,1\nb,2")[0])

    def test_summary_checks_length_and_keywords(self):
        item = {
            "check": "summary",
            "expected": ["bus", "route", "station"],
            "max_words": 8,
        }
        self.assertTrue(check_answer(item, "Council approved a bus route to the station.")[0])
        self.assertFalse(check_answer(item, "A bus route to the station was approved after a long public debate.")[0])


if __name__ == "__main__":
    unittest.main()
