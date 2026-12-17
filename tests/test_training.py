"""End-to-end learning, data, and persistence tests (short runs)."""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from transformer_block_lite import (TransformerBlockLite, make_reversal_dataset,
                                    make_splits, train_model)


class TestTraining(unittest.TestCase):
    def test_reversal_targets_are_mirrored(self):
        inputs, targets = make_reversal_dataset(50, length=8, seed=1)
        np.testing.assert_array_equal(targets, inputs[:, ::-1])

    def test_splits_use_different_sequences(self):
        splits = make_splits(n_train=200, n_val=100, n_test=100, seed=42)
        train_rows = {tuple(r) for r in splits["train"][0]}
        test_rows = {tuple(r) for r in splits["test"][0]}
        self.assertTrue(train_rows.isdisjoint(test_rows))

    def test_short_training_reduces_loss_and_learns(self):
        result = train_model(epochs=6, seed=42)
        history = result["history"]
        self.assertLess(history["train_loss"][-1], history["train_loss"][0])
        self.assertGreater(history["val_token_accuracy"][-1], 0.95)

    def test_training_is_deterministic(self):
        first = train_model(epochs=2, seed=42)
        second = train_model(epochs=2, seed=42)
        self.assertAlmostEqual(first["test"]["loss"], second["test"]["loss"],
                               places=10)

    def test_save_load_round_trip(self):
        model = TransformerBlockLite(d_model=16, n_heads=4, d_ff=32, seed=3)
        tokens = np.array([[1, 2, 3, 4, 5, 6, 7, 8]])
        before = model.predict(tokens)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model.npz")
            model.save(path)
            restored = TransformerBlockLite(d_model=16, n_heads=4, d_ff=32, seed=99)
            restored.load(path)
        np.testing.assert_array_equal(before, restored.predict(tokens))

    def test_evaluate_reports_exact_accuracy(self):
        model = TransformerBlockLite(d_model=16, n_heads=4, d_ff=32, seed=3)
        inputs, targets = make_reversal_dataset(32, length=8, seed=9)
        scores = model.evaluate(inputs, targets)
        self.assertTrue(0.0 <= scores["exact_accuracy"] <= 1.0)
        self.assertTrue(0.0 <= scores["token_accuracy"] <= 1.0)
        self.assertGreater(scores["loss"], 0.0)


if __name__ == "__main__":
    unittest.main()
