"""Synthetic sequence tasks with exact, measurable targets.

Default task -- digit reversal: input ``3 1 4 1 5 9 2 6`` must produce
``6 2 9 5 1 4 1 3`` at the same positions. Solving it requires attention to
route each output position to the mirrored input position, which makes the
learned attention map directly inspectable (an anti-diagonal pattern).
Splits use different seeds, so held-out sequences are genuinely unseen.
"""
from __future__ import annotations

import numpy as np


def make_reversal_dataset(n: int, length: int = 8, vocab_size: int = 10,
                          seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    inputs = rng.integers(0, vocab_size, size=(n, length))
    targets = inputs[:, ::-1].copy()
    return inputs, targets


def make_copy_dataset(n: int, length: int = 8, vocab_size: int = 10,
                      seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    inputs = rng.integers(0, vocab_size, size=(n, length))
    return inputs, inputs.copy()


def make_splits(n_train: int = 4096, n_val: int = 1024, n_test: int = 1024,
                length: int = 8, vocab_size: int = 10, seed: int = 42,
                task: str = "reversal") -> dict:
    maker = make_reversal_dataset if task == "reversal" else make_copy_dataset
    return {
        "train": maker(n_train, length, vocab_size, seed=seed),
        "val": maker(n_val, length, vocab_size, seed=seed + 1),
        "test": maker(n_test, length, vocab_size, seed=seed + 2),
    }
