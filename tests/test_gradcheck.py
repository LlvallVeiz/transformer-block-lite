"""Finite-difference verification of every hand-written gradient."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from transformer_block_lite import (LayerNorm, TransformerBlockLite, gelu,
                                    gradcheck, make_reversal_dataset)
from transformer_block_lite.layers import gelu_grad


class TestGradients(unittest.TestCase):
    def test_full_model_gradcheck(self):
        model = TransformerBlockLite(vocab_size=5, max_len=8, d_model=8,
                                     n_heads=2, d_ff=16, seed=7)
        tokens, targets = make_reversal_dataset(2, length=4, vocab_size=5, seed=3)
        report = gradcheck(model, tokens, targets)
        self.assertGreater(report["entries_checked"], 50)
        self.assertLess(report["max_relative_error"], 5e-5,
                        f"worst parameter: {report['worst_parameter']}")

    def test_causal_model_gradcheck(self):
        model = TransformerBlockLite(vocab_size=5, max_len=8, d_model=8,
                                     n_heads=2, d_ff=16, causal=True, seed=11)
        tokens, targets = make_reversal_dataset(2, length=4, vocab_size=5, seed=5)
        report = gradcheck(model, tokens, targets, max_per_param=3)
        self.assertLess(report["max_relative_error"], 5e-5)

    def test_relu_ffn_gradcheck(self):
        model = TransformerBlockLite(vocab_size=5, max_len=8, d_model=8,
                                     n_heads=2, d_ff=16, activation="relu",
                                     seed=13)
        tokens, targets = make_reversal_dataset(2, length=4, vocab_size=5, seed=6)
        report = gradcheck(model, tokens, targets, max_per_param=3)
        self.assertLess(report["max_relative_error"], 5e-5)

    def test_gelu_derivative_matches_finite_difference(self):
        x = np.linspace(-3, 3, 13)
        numeric = (gelu(x + 1e-6) - gelu(x - 1e-6)) / 2e-6
        np.testing.assert_allclose(gelu_grad(x), numeric, atol=1e-6)

    def test_layernorm_output_has_unit_variance(self):
        rng = np.random.default_rng(0)
        ln = LayerNorm(16)
        y = ln.forward(rng.normal(5.0, 3.0, size=(4, 16)))
        np.testing.assert_allclose(y.mean(axis=-1), 0.0, atol=1e-10)
        np.testing.assert_allclose(y.var(axis=-1), 1.0, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
