"""Checks for the leaderboard-baseline port. The FLOP tests need only the standard library;
the loss tests run on CPU and are skipped when torch or numpy is missing (as in CI)."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from marin_baseline_config import LEADERBOARD, MODEL, flops_per_token, lr_factor, model_flops, trainable_params

try:
    import numpy  # noqa: F401
    import torch
except ImportError:
    torch = None


class Flops(unittest.TestCase):
    def test_flops_per_token_matches_marin_results_file(self):
        self.assertEqual(flops_per_token(), 194_543_616)  # speedrun_results.json "_flops_per_token"

    def test_model_flops_is_1_53e17(self):
        self.assertAlmostEqual(model_flops() / LEADERBOARD["model_flops"], 1.0, places=12)
        self.assertEqual(f"{model_flops():.2e}", "1.53e+17")

    def test_parameter_count(self):
        self.assertEqual(trainable_params(), 150_215_168)

    def test_lr_schedule_constant_then_linear_to_10_percent(self):
        self.assertEqual(lr_factor(0), 1.0)
        self.assertEqual(lr_factor(499), 1.0)
        self.assertAlmostEqual(lr_factor(750), 0.55)
        self.assertAlmostEqual(lr_factor(1000), 0.1)


@unittest.skipIf(torch is None, "needs torch and numpy")
class Loss(unittest.TestCase):
    def setUp(self):
        import leaderboard_baseline as lb
        self.lb = lb

    def test_uniform_logits_give_log2_vocab_bits_per_token(self):
        n, d, vocab = 50, 8, 1000
        h = torch.randn(n, d)
        w = torch.zeros(d, vocab)  # all logits equal
        t = torch.randint(0, vocab, (n,))
        loss = self.lb.make_linear_ce()(h, w, t, torch.ones(n), 16)
        n_bytes = 173.0
        bpb = self.lb.bits_per_byte(float(loss), n_bytes)
        self.assertAlmostEqual(bpb, math.log2(vocab) * n / n_bytes, places=4)

    def test_chunked_loss_and_gradients_equal_full(self):
        torch.manual_seed(0)
        n, d, vocab = 37, 16, 300
        h = torch.randn(n, d, dtype=torch.float64).float().requires_grad_()
        w = (0.3 * torch.randn(d, vocab)).requires_grad_()
        t = torch.randint(0, vocab, (n,))
        wt = (torch.rand(n) > 0.2).float()
        chunked = self.lb.make_linear_ce()(h, w, t, wt, 5)
        chunked.backward()
        gh, gw = h.grad.clone(), w.grad.clone()
        h.grad = w.grad = None
        full = (torch.nn.functional.cross_entropy(h @ w, t, reduction="none") * wt).sum()
        full.backward()
        self.assertAlmostEqual(float(chunked), float(full), places=3)
        self.assertTrue(torch.allclose(gh, h.grad, atol=1e-5))
        self.assertTrue(torch.allclose(gw, w.grad, atol=1e-5))

    def test_per_token_loss_matches_cross_entropy(self):
        h, w = torch.randn(20, 8), torch.randn(8, 50)
        t = torch.randint(0, 50, (20,))
        ours = self.lb.per_token_loss(h, w, t, 7)
        ref = torch.nn.functional.cross_entropy(h @ w, t, reduction="none")
        self.assertTrue(torch.allclose(ours, ref, atol=1e-5))

    def test_last_position_has_no_weight(self):
        x = torch.arange(12).view(2, 6)
        tgt, wt = self.lb.targets_and_weights(x)
        self.assertEqual(tgt.view(2, 6)[0, :5].tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(wt.view(2, 6)[:, -1].tolist(), [0.0, 0.0])
        self.assertEqual(float(wt.sum()), 10.0)

    def test_byte_level_alphabet_round_trips_all_bytes(self):
        table = self.lb.bytes_to_unicode()
        self.assertEqual(len(table), 256)
        self.assertEqual(len(set(table.values())), 256)
        self.assertEqual(MODEL["vocab_size"], 128_256)


if __name__ == "__main__":
    unittest.main()
