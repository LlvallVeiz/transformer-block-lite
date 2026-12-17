"""Primitive layers with hand-written forward and backward passes.

Only NumPy is used. Every layer exposes ``params`` / ``grads`` dicts so the
model can collect, check, save, and optimise all parameters uniformly.
"""
from __future__ import annotations

import numpy as np


def xavier(rng: np.random.Generator, fan_in: int, fan_out: int) -> np.ndarray:
    """Glorot/Xavier uniform initialisation (Glorot & Bengio, 2010)."""
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=(fan_in, fan_out))


def sinusoidal_positional_encoding(length: int, d_model: int) -> np.ndarray:
    """Fixed sinusoidal positional encoding from Vaswani et al. (2017).

    PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
    """
    positions = np.arange(length)[:, None]
    div = np.exp(np.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
    pe = np.zeros((length, d_model))
    pe[:, 0::2] = np.sin(positions * div)
    # When d_model is odd the cosine half has one fewer column.
    pe[:, 1::2] = np.cos(positions * div[: pe[:, 1::2].shape[1]])
    return pe


def gelu(x: np.ndarray) -> np.ndarray:
    """GELU, tanh approximation (Hendrycks & Gimpel, 2016)."""
    c = np.sqrt(2.0 / np.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x ** 3)))


def gelu_grad(x: np.ndarray) -> np.ndarray:
    """Derivative of the tanh-approximation GELU above."""
    c = np.sqrt(2.0 / np.pi)
    u = c * (x + 0.044715 * x ** 3)
    tanh_u = np.tanh(u)
    du_dx = c * (1.0 + 3.0 * 0.044715 * x ** 2)
    return 0.5 * (1.0 + tanh_u) + 0.5 * x * (1.0 - tanh_u ** 2) * du_dx


class LayerNorm:
    """Layer normalisation over the last axis (Ba, Kiros & Hinton, 2016)."""

    def __init__(self, d_model: int, eps: float = 1e-5):
        self.eps = eps
        self.params = {"gamma": np.ones(d_model), "beta": np.zeros(d_model)}
        self.grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._cache = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        mu = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + self.eps)
        x_hat = (x - mu) * inv_std
        self._cache = (x, mu, var, inv_std, x_hat)
        return self.params["gamma"] * x_hat + self.params["beta"]

    def backward(self, dy: np.ndarray) -> np.ndarray:
        x, mu, var, inv_std, x_hat = self._cache
        d = x.shape[-1]
        self.grads["gamma"] = np.sum(dy * x_hat, axis=tuple(range(dy.ndim - 1)))
        self.grads["beta"] = np.sum(dy, axis=tuple(range(dy.ndim - 1)))
        dx_hat = dy * self.params["gamma"]
        dvar = np.sum(dx_hat * (x - mu) * -0.5 * (var + self.eps) ** -1.5,
                      axis=-1, keepdims=True)
        dmu = (np.sum(dx_hat * -inv_std, axis=-1, keepdims=True)
               + dvar * np.mean(-2.0 * (x - mu), axis=-1, keepdims=True))
        return dx_hat * inv_std + dvar * 2.0 * (x - mu) / d + dmu / d


class FeedForward:
    """Position-wise two-layer MLP: d_model -> d_ff -> d_model."""

    def __init__(self, d_model: int, d_ff: int, rng: np.random.Generator,
                 activation: str = "gelu"):
        if activation not in ("gelu", "relu"):
            raise ValueError("activation must be 'gelu' or 'relu'")
        self.activation = activation
        self.params = {
            "W1": xavier(rng, d_model, d_ff), "b1": np.zeros(d_ff),
            "W2": xavier(rng, d_ff, d_model), "b2": np.zeros(d_model),
        }
        self.grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._cache = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        p = self.params
        pre = x @ p["W1"] + p["b1"]
        hidden = gelu(pre) if self.activation == "gelu" else np.maximum(pre, 0.0)
        self._cache = (x, pre, hidden)
        return hidden @ p["W2"] + p["b2"]

    def backward(self, dy: np.ndarray) -> np.ndarray:
        x, pre, hidden = self._cache
        p = self.params
        flat_h = hidden.reshape(-1, hidden.shape[-1])
        flat_dy = dy.reshape(-1, dy.shape[-1])
        self.grads["W2"] = flat_h.T @ flat_dy
        self.grads["b2"] = flat_dy.sum(axis=0)
        dhidden = dy @ p["W2"].T
        dpre = dhidden * (gelu_grad(pre) if self.activation == "gelu"
                          else (pre > 0.0))
        flat_x = x.reshape(-1, x.shape[-1])
        flat_dpre = dpre.reshape(-1, dpre.shape[-1])
        self.grads["W1"] = flat_x.T @ flat_dpre
        self.grads["b1"] = flat_dpre.sum(axis=0)
        return dpre @ p["W1"].T


class Dropout:
    """Inverted dropout; identity at eval time or when p == 0."""

    def __init__(self, p: float = 0.0):
        if not 0.0 <= p < 1.0:
            raise ValueError("dropout p must be in [0, 1)")
        self.p = p
        self._mask = None

    def forward(self, x: np.ndarray, train: bool,
                rng: np.random.Generator | None = None) -> np.ndarray:
        if not train or self.p == 0.0:
            self._mask = None
            return x
        rng = rng or np.random.default_rng()
        self._mask = (rng.random(x.shape) >= self.p) / (1.0 - self.p)
        return x * self._mask

    def backward(self, dy: np.ndarray) -> np.ndarray:
        return dy if self._mask is None else dy * self._mask
