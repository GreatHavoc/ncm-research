import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from generate import load_model
from ncm import Generator, NCMConfig, ResidualVQ, Tokenizer, area_resize, linear_resize
from train import evaluate_free_generation, learning_rate_multiplier


class NCMTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.config = NCMConfig(
            seq_len=16,
            levels=(1, 4, 8, 16),
            latent_dim=8,
            codebook_size=16,
            generator_dim=16,
            generator_layers=2,
            heads=2,
            dropout=0.0,
        )
        self.tokenizer = Tokenizer(vocab=12, config=self.config)
        self.generator = Generator(self.tokenizer, self.config)
        self.ids = torch.randint(0, 12, (3, 16))

    def test_unused_codebook_rows_stay_nonzero_after_ema_update(self):
        vq = ResidualVQ(self.config)
        z = torch.randn(2, self.config.seq_len, self.config.latent_dim)
        vq.quantize(z, update_ema=True)
        for codebook in vq.codebooks:
            self.assertTrue((codebook.weight.square().sum(-1) > 0).all())

    def test_quantization_matches_brute_force_residual_sum(self):
        vq = ResidualVQ(self.config)
        with torch.no_grad():
            for k, codebook in enumerate(vq.codebooks):
                values = torch.arange(codebook.weight.numel()).reshape_as(codebook.weight)
                codebook.weight.copy_((values + 1 + k * 1000) / 10000)
        z = torch.randn(2, self.config.seq_len, self.config.latent_dim)
        codes, partials, _ = vq.quantize(z)
        residual = z.clone()
        cumulative = torch.zeros_like(z)
        for k, length in enumerate(self.config.levels):
            vectors = area_resize(residual, length)
            distances = (
                vectors.square().sum(-1, keepdim=True)
                + vq.codebooks[k].weight.square().sum(-1)
                - 2 * vectors @ vq.codebooks[k].weight.t()
            )
            expected_codes = distances.argmin(-1)
            cumulative = cumulative + linear_resize(vq.codebooks[k](expected_codes), z.shape[1])
            residual = residual - linear_resize(vq.codebooks[k](expected_codes), z.shape[1])
            self.assertTrue(torch.equal(codes[k], expected_codes))
            torch.testing.assert_close(partials[k], cumulative)

    def test_eval_mode_freezes_ema_buffers(self):
        self.tokenizer.eval()
        before = {
            name: value.clone() for name, value in self.tokenizer.vq.named_buffers()
            if name.startswith("ema_")
        }
        self.tokenizer(self.ids)
        self.tokenizer.encode(self.ids)
        for name, value in self.tokenizer.vq.named_buffers():
            if name.startswith("ema_"):
                self.assertTrue(torch.equal(value, before[name]))

    def test_nested_dropout_decodes_the_sampled_prefix(self):
        self.tokenizer.config.nested_dropout = 1.0
        self.tokenizer.train()
        z = self.tokenizer.latent(self.ids)
        codes, partials, terms = self.tokenizer.vq.quantize(z)
        with patch.object(self.tokenizer.vq, "quantize", return_value=(codes, partials, terms)):
            with patch("torch.randint", return_value=torch.tensor(2)):
                _, vq_loss, logits, returned_codes = self.tokenizer(self.ids)
        expected_latent = z + (partials[1] - z).detach()
        torch.testing.assert_close(logits, self.tokenizer.decoder(expected_latent))
        torch.testing.assert_close(vq_loss, torch.stack(terms[:2]).mean())
        for actual, expected in zip(returned_codes, codes):
            self.assertTrue(torch.equal(actual, expected))

    def test_checkpoint_round_trip_preserves_outputs(self):
        self.tokenizer.eval()
        self.generator.eval()
        conditioning, _ = self.generator.conditions(self.tokenizer, self.ids)
        expected_logits = self.generator(conditioning)
        expected_tokens, _, _ = self.generator.generate(self.tokenizer, batch=1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ncm.pt"
            torch.save({
                "config": self.config.to_dict(),
                "chars": [str(index) for index in range(12)],
                "tokenizer": self.tokenizer.state_dict(),
                "generator": self.generator.state_dict(),
            }, path)
            loaded_tokenizer, loaded_generator, chars = load_model(path)
        self.assertEqual(chars, [str(index) for index in range(12)])
        loaded_conditioning, _ = loaded_generator.conditions(loaded_tokenizer, self.ids)
        actual_logits = loaded_generator(loaded_conditioning)
        actual_tokens, _, _ = loaded_generator.generate(loaded_tokenizer, batch=1)
        for expected, actual in zip(expected_logits, actual_logits):
            torch.testing.assert_close(expected, actual)
        self.assertTrue(torch.equal(expected_tokens, actual_tokens))

    def test_tokenizer_shapes_and_gradients(self):
        ce, vq_loss, logits, codes = self.tokenizer(self.ids)
        self.assertEqual(logits.shape, (3, 16, 12))
        self.assertEqual([code.shape for code in codes], [(3, 1), (3, 4), (3, 8), (3, 16)])
        self.assertTrue(torch.isfinite(ce + vq_loss))
        (ce + vq_loss).backward()
        self.assertIsNotNone(self.tokenizer.token.weight.grad)
        self.assertTrue(torch.isfinite(self.tokenizer.token.weight.grad).all())

    def test_cumulative_residual_codes_have_expected_shapes(self):
        codes = self.tokenizer.encode(self.ids)
        partials = self.tokenizer.vq.cumulative_from_codes(codes)
        self.assertEqual(len(partials), len(self.config.levels))
        self.assertTrue(all(partial.shape == (3, 16, 8) for partial in partials))
        self.assertTrue(torch.isfinite(partials[-1]).all())

    def test_full_training_pass_matches_one_pass_per_level(self):
        conditioning, codes = self.generator.conditions(self.tokenizer, self.ids)
        full = self.generator(conditioning)
        offset = 0
        for k, length in enumerate(self.config.levels):
            hidden = self.generator._stack(3, [(k, conditioning[k])])
            sequential = self.generator.heads[k](hidden)
            torch.testing.assert_close(full[k], sequential, atol=2e-5, rtol=1e-4)
            offset += length
        loss = self.generator.loss(full, codes)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(self.generator.prefix.grad)

    def test_corruption_changes_inputs_but_not_targets(self):
        clean_conditioning, clean_codes = self.generator.conditions(self.tokenizer, self.ids)
        corrupt_conditioning, targets = self.generator.conditions(
            self.tokenizer, self.ids, corrupt=True
        )
        for clean, target in zip(clean_codes, targets):
            self.assertTrue(torch.equal(clean, target))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(clean_conditioning, corrupt_conditioning)))

    def test_generation_uses_one_generator_call_per_level(self):
        calls = 0
        original = self.generator._stack

        def counted(*args, **kwargs):
            nonlocal calls
            calls += 1
            return original(*args, **kwargs)

        self.generator._stack = counted
        tokens, codes, trajectory = self.generator.generate(
            self.tokenizer, batch=2, trajectory=True
        )
        self.assertEqual(calls, len(self.config.levels))
        self.assertEqual(tokens.shape, (2, 16))
        self.assertEqual(len(codes), len(self.config.levels))
        self.assertEqual(len(trajectory), len(self.config.levels))

    def test_loss_weights_every_code_position_equally(self):
        logits = [
            torch.randn(2, length, self.config.codebook_size, requires_grad=True)
            for length in self.config.levels
        ]
        codes = [torch.randint(0, self.config.codebook_size, (2, length)) for length in self.config.levels]
        expected = sum(
            F.cross_entropy(logit.flatten(0, 1), code.flatten()) * length
            for logit, code, length in zip(logits, codes, self.config.levels)
        ) / sum(self.config.levels)
        torch.testing.assert_close(self.generator.loss(logits, codes), expected)

    def test_learning_rate_warms_up_and_reaches_floor(self):
        self.assertAlmostEqual(learning_rate_multiplier(0, 1000, 100), 0.01)
        self.assertAlmostEqual(learning_rate_multiplier(99, 1000, 100), 1.0)
        self.assertAlmostEqual(learning_rate_multiplier(999, 1000, 100), 0.1, delta=1e-5)

    def test_sampling_rejects_invalid_settings(self):
        logits = torch.randn(2, 4, self.config.codebook_size)
        with self.assertRaises(ValueError):
            self.generator.sample(logits, temperature=-1)
        with self.assertRaises(ValueError):
            self.generator.sample(logits, temperature=float("nan"))
        with self.assertRaises(ValueError):
            self.generator.sample(logits, top_k=-1)

    def test_config_rejects_invalid_head_and_probability_values(self):
        invalid = [
            {"heads": 0},
            {"heads": -1},
            {"ema_decay": 1.0},
            {"corruption_start": -0.1},
            {"corruption_end": 1.1},
            {"commitment": -1.0},
        ]
        for overrides in invalid:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                NCMConfig(**{**self.config.to_dict(), **overrides})

    def test_free_generation_metrics_handle_one_position(self):
        config = NCMConfig(
            seq_len=1, levels=(1,), latent_dim=8, codebook_size=16,
            generator_dim=16, generator_layers=1, heads=2, dropout=0.0,
        )
        tokenizer = Tokenizer(12, config)
        generator = Generator(tokenizer, config)
        data = torch.tensor([1])
        result = evaluate_free_generation(generator, tokenizer, data, data, samples=4)
        self.assertIsNone(result["bigram_nll"])
        self.assertIsNone(result["distinct_2"])

    def test_config_rejects_duplicate_levels(self):
        with self.assertRaises(ValueError):
            NCMConfig(seq_len=16, levels=(1, 8, 8, 16))


if __name__ == "__main__":
    unittest.main()
