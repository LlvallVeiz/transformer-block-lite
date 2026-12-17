"""Multi-head self-attention from scratch, forward and backward.

    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V      (Vaswani et al., 2017)

Supports an optional causal (decoder-style) mask and dropout on the
attention weights. The last attention weights are kept for visualisation.
"""
from __future__ import annotations

import numpy as np

from .layers import Dropout, xavier


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)  # numerical stability
    exp = np.exp(x)
    return exp / exp.sum(axis=axis, keepdims=True)


class MultiHeadSelfAttention:
    def __init__(self, d_model: int, n_heads: int, rng: np.random.Generator,
                 dropout: float = 0.0, causal: bool = False):
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model, self.n_heads = d_model, n_heads
        self.d_head = d_model // n_heads
        self.causal = causal
        self.attn_dropout = Dropout(dropout)
        self.params = {
            "Wq": xavier(rng, d_model, d_model), "bq": np.zeros(d_model),
            "Wk": xavier(rng, d_model, d_model), "bk": np.zeros(d_model),
            "Wv": xavier(rng, d_model, d_model), "bv": np.zeros(d_model),
            "Wo": xavier(rng, d_model, d_model), "bo": np.zeros(d_model),
        }
        self.grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.last_attention: np.ndarray | None = None  # (batch, heads, L, L)
        self._cache = None

    def _split_heads(self, x: np.ndarray) -> np.ndarray:
        n, length, _ = x.shape
        return x.reshape(n, length, self.n_heads, self.d_head).transpose(0, 2, 1, 3)

    def forward(self, x: np.ndarray, train: bool = False,
                rng: np.random.Generator | None = None) -> np.ndarray:
        p = self.params
        q = self._split_heads(x @ p["Wq"] + p["bq"])
        k = self._split_heads(x @ p["Wk"] + p["bk"])
        v = self._split_heads(x @ p["Wv"] + p["bv"])
        scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(self.d_head)
        if self.causal:
            length = x.shape[1]
            mask = np.triu(np.ones((length, length), dtype=bool), k=1)
            scores = np.where(mask, -1e9, scores)
        weights = softmax(scores, axis=-1)
        self.last_attention = weights
        dropped = self.attn_dropout.forward(weights, train=train, rng=rng)
        context_h = dropped @ v                       # (n, heads, L, d_head)
        n, length = x.shape[0], x.shape[1]
        context = context_h.transpose(0, 2, 1, 3).reshape(n, length, self.d_model)
        self._cache = (x, q, k, v, weights, dropped, context)
        return context @ p["Wo"] + p["bo"]

    def backward(self, dy: np.ndarray) -> np.ndarray:
        x, q, k, v, weights, dropped, context = self._cache
        p = self.params
        n, length = x.shape[0], x.shape[1]
        flat_ctx = context.reshape(-1, self.d_model)
        flat_dy = dy.reshape(-1, self.d_model)
        self.grads["Wo"] = flat_ctx.T @ flat_dy
        self.grads["bo"] = flat_dy.sum(axis=0)
        dcontext = dy @ p["Wo"].T
        dcontext_h = dcontext.reshape(n, length, self.n_heads, self.d_head)
        dcontext_h = dcontext_h.transpose(0, 2, 1, 3)
        d_dropped = dcontext_h @ v.transpose(0, 1, 3, 2)
        dv = dropped.transpose(0, 1, 3, 2) @ dcontext_h
        dweights = self.attn_dropout.backward(d_dropped)
        # Softmax Jacobian: dS = P * (dP - sum(dP * P))
        dscores = weights * (dweights - np.sum(dweights * weights, axis=-1,
                                               keepdims=True))
        scale = 1.0 / np.sqrt(self.d_head)
        dq = (dscores @ k) * scale
        dk = (dscores.transpose(0, 1, 3, 2) @ q) * scale

        def merge(t: np.ndarray) -> np.ndarray:
            return t.transpose(0, 2, 1, 3).reshape(n, length, self.d_model)

        dq, dk, dv = merge(dq), merge(dk), merge(dv)
        flat_x = x.reshape(-1, self.d_model)
        dx = np.zeros_like(x)
        for name, dproj in (("q", dq), ("k", dk), ("v", dv)):
            flat_d = dproj.reshape(-1, self.d_model)
            self.grads[f"W{name}"] = flat_x.T @ flat_d
            self.grads[f"b{name}"] = flat_d.sum(axis=0)
            dx += dproj @ p[f"W{name}"].T
        return dx
