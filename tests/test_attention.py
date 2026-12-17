"""Attention, positional encoding, and block shape/masking tests."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from transformer_block_lite import (MultiHeadSelfAttention, TransformerBlock,
                                    TransformerBlockLite, softmax,
                                    sinusoidal_positional_encoding)


class TestAttention(unittest.TestCase):
    def test_softmax_rows_sum_to_one_and_stable(self):
        probs = softmax(np.array([[1000.0, 1001.0, 999.0]]))
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=12)
        self.assertTrue(np.all(np.isfinite(probs)))

    def test_attention_weights_are_distributions(self):
        rng = np.random.default_rng(0)
        attn = MultiHeadSelfAttention(16, 4, rng)
        out = attn.forward(rng.normal(size=(2, 5, 16)))
        self.assertEqual(out.shape, (2, 5, 16))
        np.testing.assert_allclose(attn.last_attention.sum(axis=-1),
                                   np.ones((2, 4, 5)), atol=1e-10)

    def test_causal_mask_blocks_future(self):
        rng = np.random.default_rng(1)
        attn = MultiHeadSelfAttention(8, 2, rng, causal=True)
        attn.forward(rng.normal(size=(1, 4, 8)))
        weights = attn.last_attention[0, 0]
        self.assertTrue(np.allclose(np.triu(weights, k=1), 0.0, atol=1e-8))

    def test_head_count_must_divide_d_model(self):
        with self.assertRaises(ValueError):
            MultiHeadSelfAttention(10, 3, np.random.default_rng(0))

    def test_positional_encoding_first_row_and_odd_width(self):
        pe = sinusoidal_positional_encoding(6, 7)
        self.assertEqual(pe.shape, (6, 7))
        np.testing.assert_allclose(pe[0, 0::2], 0.0, atol=1e-12)  # sin(0)
        np.testing.assert_allclose(pe[0, 1::2], 1.0, atol=1e-12)  # cos(0)

    def test_block_preserves_shape(self):
        rng = np.random.default_rng(2)
        block = TransformerBlock(16, 4, 32, rng, dropout=0.1)
        x = rng.normal(size=(3, 6, 16))
        self.assertEqual(block.forward(x, train=True, rng=rng).shape, x.shape)
        self.assertEqual(block.backward(np.ones_like(x)).shape, x.shape)

    def test_model_rejects_overlong_sequence(self):
        model = TransformerBlockLite(max_len=4, d_model=8, n_heads=2, d_ff=16)
        with self.assertRaises(ValueError):
            model.forward(np.zeros((1, 5), dtype=int))


if __name__ == "__main__":
    unittest.main()
