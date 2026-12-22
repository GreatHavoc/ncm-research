import unittest

from score_blinded_review import score_rows


class BlindedReviewTests(unittest.TestCase):
    def test_scores_blinded_labels_with_key(self):
        key = [
            {"dataset_index": 1, "A": "nim", "B": "nllb"},
            {"dataset_index": 2, "A": "nllb", "B": "nim"},
        ]
        labels = [
            {"dataset_index": 1, "adequacy_A": 5, "adequacy_B": 4, "severe_error_A": False, "severe_error_B": False, "preference": "A"},
            {"dataset_index": 2, "adequacy_A": 3, "adequacy_B": 4, "severe_error_A": True, "severe_error_B": False, "preference": "B"},
        ]
        result = score_rows(labels, key)
        self.assertEqual(result["preference_counts"]["nim_win"], 2)
        self.assertEqual(result["mean_adequacy"]["nim"], 4.5)
        self.assertEqual(result["mean_adequacy"]["nllb"], 3.5)
        self.assertEqual(result["severe_error_rate"]["nllb"], 0.5)

    def test_rejects_mismatched_indices(self):
        with self.assertRaises(ValueError):
            score_rows([{"dataset_index": 1}], [{"dataset_index": 2, "A": "nim", "B": "nllb"}])


if __name__ == "__main__":
    unittest.main()
