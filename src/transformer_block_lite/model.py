"""Sequence-to-sequence classifier built on a single transformer block.

    tokens -> embedding + sinusoidal positions -> 1x TransformerBlock
           -> final LayerNorm -> linear head -> per-position logits

Loss is mean cross-entropy over all positions, with a hand-written
backward pass through every component (embedding included).
"""
from __future__ import annotations

import numpy as np

from .attention import softmax
from .block import TransformerBlock
from .layers import LayerNorm, sinusoidal_positional_encoding, xavier


class TransformerBlockLite:
    def __init__(self, vocab_size: int = 10, max_len: int = 16, d_model: int = 64,
                 n_heads: int = 4, d_ff: int = 128, dropout: float = 0.0,
                 causal: bool = False, activation: str = "gelu", seed: int = 0):
        self.vocab_size, self.max_len, self.d_model = vocab_size, max_len, d_model
        rng = np.random.default_rng(seed)
        self.embedding = rng.normal(0.0, 1.0 / np.sqrt(d_model),
                                    size=(vocab_size, d_model))
        self.embedding_grad = np.zeros_like(self.embedding)
        self.positions = sinusoidal_positional_encoding(max_len, d_model)
        self.block = TransformerBlock(d_model, n_heads, d_ff, rng,
                                      dropout=dropout, causal=causal,
                                      activation=activation)
        self.final_ln = LayerNorm(d_model)
        self.head_params = {"W": xavier(rng, d_model, vocab_size),
                            "b": np.zeros(vocab_size)}
        self.head_grads = {k: np.zeros_like(v) for k, v in self.head_params.items()}
        self._cache = None

    # -- parameter bookkeeping -------------------------------------------------
    def params(self) -> dict[str, np.ndarray]:
        out = {"embedding": self.embedding}
        for mod_name, module in self.block.named_modules().items():
            for k, v in module.params.items():
                out[f"block.{mod_name}.{k}"] = v
        for k, v in self.final_ln.params.items():
            out[f"final_ln.{k}"] = v
        for k, v in self.head_params.items():
            out[f"head.{k}"] = v
        return out

    def grads(self) -> dict[str, np.ndarray]:
        out = {"embedding": self.embedding_grad}
        for mod_name, module in self.block.named_modules().items():
            for k, v in module.grads.items():
                out[f"block.{mod_name}.{k}"] = v
        for k, v in self.final_ln.grads.items():
            out[f"final_ln.{k}"] = v
        for k, v in self.head_grads.items():
            out[f"head.{k}"] = v
        return out

    def num_parameters(self) -> int:
        return int(sum(v.size for v in self.params().values()))

    def save(self, path: str) -> None:
        np.savez(path, **self.params())

    def load(self, path: str) -> None:
        with np.load(path) as data:
            for name, param in self.params().items():
                param[...] = data[name]

    # -- forward / backward ------------------------------------------------------
    def forward(self, tokens: np.ndarray, train: bool = False,
                rng: np.random.Generator | None = None) -> np.ndarray:
        length = tokens.shape[1]
        if length > self.max_len:
            raise ValueError(f"sequence length {length} > max_len {self.max_len}")
        x = self.embedding[tokens] + self.positions[:length]
        x = self.block.forward(x, train=train, rng=rng)
        normed = self.final_ln.forward(x)
        logits = normed @ self.head_params["W"] + self.head_params["b"]
        self._cache = (tokens, normed)
        return logits

    def loss_and_grads(self, tokens: np.ndarray, targets: np.ndarray,
                       train: bool = True,
                       rng: np.random.Generator | None = None) -> float:
        """Forward + full backward; fills every grad, returns mean CE loss."""
        logits = self.forward(tokens, train=train, rng=rng)
        probs = softmax(logits, axis=-1)
        n, length, _ = logits.shape
        picked = probs[np.arange(n)[:, None], np.arange(length)[None, :], targets]
        loss = float(-np.log(np.maximum(picked, 1e-12)).mean())
        dlogits = probs.copy()
        dlogits[np.arange(n)[:, None], np.arange(length)[None, :], targets] -= 1.0
        dlogits /= (n * length)
        _, normed = self._cache
        self.head_grads["W"] = normed.reshape(-1, self.d_model).T @ \
            dlogits.reshape(-1, self.vocab_size)
        self.head_grads["b"] = dlogits.sum(axis=(0, 1))
        dnormed = dlogits @ self.head_params["W"].T
        dx = self.block.backward(self.final_ln.backward(dnormed))
        self.embedding_grad = np.zeros_like(self.embedding)
        np.add.at(self.embedding_grad, tokens, dx)
        return loss

    def predict(self, tokens: np.ndarray) -> np.ndarray:
        return self.forward(tokens, train=False).argmax(axis=-1)

    def evaluate(self, tokens: np.ndarray, targets: np.ndarray,
                 batch_size: int = 256) -> dict:
        """Loss, per-token accuracy, and exact-sequence accuracy."""
        total_loss, correct, exact, count = 0.0, 0, 0, len(tokens)
        for start in range(0, count, batch_size):
            xb, yb = tokens[start:start + batch_size], targets[start:start + batch_size]
            logits = self.forward(xb, train=False)
            probs = softmax(logits, axis=-1)
            n, length, _ = logits.shape
            picked = probs[np.arange(n)[:, None], np.arange(length)[None, :], yb]
            total_loss += float(-np.log(np.maximum(picked, 1e-12)).sum())
            pred = logits.argmax(axis=-1)
            correct += int((pred == yb).sum())
            exact += int((pred == yb).all(axis=1).sum())
        return {"loss": total_loss / (count * targets.shape[1]),
                "token_accuracy": correct / (count * targets.shape[1]),
                "exact_accuracy": exact / count}
