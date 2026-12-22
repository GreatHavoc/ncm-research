import unittest

import torch

from finetune_wmt import adjacent_repetition_loss, token_consistency_weights
from consistency import (
    adjacent_duplicates,
    align_samples,
    canonical_number,
    normalize_for_match,
    numeric_consistency,
)


class ConsistencyTests(unittest.TestCase):
    def test_german_and_english_numbers_normalize(self):
        self.assertEqual(canonical_number("4,9"), "4.9")
        self.assertEqual(canonical_number("4.9"), "4.9")
        self.assertEqual(canonical_number("1.099"), "1099")
        self.assertEqual(canonical_number("1,099"), "1099")
        self.assertEqual(canonical_number("15 000"), "15000")

    def test_numeric_mismatch_is_detected(self):
        result = numeric_consistency("Der Wert beträgt 4,9 Millionen.", "The value is 4 million.")
        self.assertFalse(result["consistent"])
        self.assertEqual(result["missing"], {"4.9": 1})
        result = numeric_consistency("Der Wert beträgt 4,9 Millionen.", "The value is 4.9 million.")
        self.assertTrue(result["consistent"])

    def test_adjacent_duplicates_ignore_case(self):
        self.assertEqual(adjacent_duplicates("TV TV and vegan vegan."), ["tv", "vegan"])

    def test_consistency_loss_weights(self):
        weights = token_consistency_weights(["<pad>", "4", "Alice", "the"], "<pad>")
        self.assertEqual(weights.tolist(), [0.0, 5.0, 4.0, 1.0])

    def test_adjacent_repetition_loss(self):
        logits = torch.zeros(1, 3, 4)
        valid = torch.ones(1, 3, dtype=torch.bool)
        self.assertAlmostEqual(adjacent_repetition_loss(logits, valid).item(), 0.25)
        self.assertAlmostEqual(adjacent_repetition_loss(logits, valid[0]).item(), 0.25)
        logits = torch.full((1, 3, 4), -10.0)
        logits[:, :, 0] = 10.0
        self.assertAlmostEqual(adjacent_repetition_loss(logits, valid).item(), 1.0)
        logits = torch.full((1, 3, 4), -10.0)
        logits[:, 0, 0] = 10.0
        logits[:, 1, 1] = 10.0
        logits[:, 2, 0] = 10.0
        self.assertAlmostEqual(adjacent_repetition_loss(logits, valid).item(), 0.0)

    def test_align_samples_uses_dataset_indices(self):
        samples = [{"dataset_index": 2}, {"dataset_index": 1}]
        baseline = [{"dataset_index": 1}, {"dataset_index": 2}]
        self.assertEqual(align_samples(samples, baseline), [{"dataset_index": 2}, {"dataset_index": 1}])
        with self.assertRaises(ValueError):
            align_samples(samples, [{"dataset_index": 1}])

    def test_entity_normalization_handles_case_and_diacritics(self):
        self.assertEqual(normalize_for_match("Anthony Whealy Tripodi"), "anthonywhealytripodi")
        self.assertEqual(normalize_for_match("Müller"), "muller")


if __name__ == "__main__":
    unittest.main()
