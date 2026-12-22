import unittest

from demo_server import parse_translate_request


class DemoServerTests(unittest.TestCase):
    def test_defaults(self):
        text, seed = parse_translate_request({"text": "  Der Wert beträgt 4,9 Millionen Euro.  "})
        self.assertEqual(text, "Der Wert beträgt 4,9 Millionen Euro.")
        self.assertEqual(seed, 42)

    def test_rejects_bad_values(self):
        for payload in ({"text": ""}, {"text": "x" * 2001}, {"text": "Hallo", "seed": -1}, {"text": "Hallo", "seed": "abc"}):
            with self.assertRaises(ValueError):
                parse_translate_request(payload)


if __name__ == "__main__":
    unittest.main()
