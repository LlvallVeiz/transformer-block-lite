"""Training loop: mini-batch Adam with a cosine learning-rate schedule."""
from __future__ import annotations

import math
import time

import numpy as np

from .data import make_splits
from .model import TransformerBlockLite
from .optim import Adam


def train_model(epochs: int = 20, seed: int = 42, lr: float = 3e-3,
                batch_size: int = 64, length: int = 8, task: str = "reversal",
                d_model: int = 64, n_heads: int = 4, d_ff: int = 128,
                dropout: float = 0.0, verbose: bool = False) -> dict:
    """Train one block on the reversal (or copy) task; return run artefacts."""
    splits = make_splits(length=length, seed=seed, task=task)
    model = TransformerBlockLite(vocab_size=10, max_len=max(16, length),
                                 d_model=d_model, n_heads=n_heads, d_ff=d_ff,
                                 dropout=dropout, seed=seed)
    optimiser = Adam(model.params(), lr=lr)
    rng = np.random.default_rng(seed + 100)
    x_train, y_train = splits["train"]
    x_val, y_val = splits["val"]
    steps_per_epoch = math.ceil(len(x_train) / batch_size)
    total_steps = epochs * steps_per_epoch
    history = {"epoch": [], "train_loss": [], "val_loss": [],
               "val_token_accuracy": [], "val_exact_accuracy": []}
    started = time.perf_counter()
    step = 0
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(x_train))
        epoch_loss, seen = 0.0, 0
        for start in range(0, len(x_train), batch_size):
            idx = order[start:start + batch_size]
            # Cosine decay to 10% of the initial learning rate.
            frac = step / max(1, total_steps - 1)
            current_lr = lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
            loss = model.loss_and_grads(x_train[idx], y_train[idx],
                                        train=True, rng=rng)
            optimiser.step(model.grads(), lr=current_lr)
            epoch_loss += loss * len(idx)
            seen += len(idx)
            step += 1
        val = model.evaluate(x_val, y_val)
        history["epoch"].append(epoch)
        history["train_loss"].append(epoch_loss / seen)
        history["val_loss"].append(val["loss"])
        history["val_token_accuracy"].append(val["token_accuracy"])
        history["val_exact_accuracy"].append(val["exact_accuracy"])
        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == epochs):
            print(f"epoch {epoch:3d}  train_loss={epoch_loss / seen:.4f}  "
                  f"val_loss={val['loss']:.4f}  "
                  f"val_token_acc={val['token_accuracy']:.4f}  "
                  f"val_exact_acc={val['exact_accuracy']:.4f}")
    test = model.evaluate(*splits["test"])
    return {"model": model, "history": history, "splits": splits,
            "test": test, "seconds": time.perf_counter() - started,
            "config": {"epochs": epochs, "seed": seed, "lr": lr,
                       "batch_size": batch_size, "length": length, "task": task,
                       "d_model": d_model, "n_heads": n_heads, "d_ff": d_ff,
                       "dropout": dropout,
                       "parameters": model.num_parameters()}}
