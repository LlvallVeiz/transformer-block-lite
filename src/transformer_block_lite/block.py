"""One pre-norm transformer block: attention + FFN, each with a residual.

    x = x + Dropout(Attention(LayerNorm(x)))
    x = x + Dropout(FFN(LayerNorm(x)))

Pre-norm (norm inside the residual branch) is the modern variant of the
original post-norm block of Vaswani et al. (2017); it trains stably without
a long learning-rate warm-up at this scale.
"""
from __future__ import annotations

import numpy as np

from .attention import MultiHeadSelfAttention
from .layers import Dropout, FeedForward, LayerNorm


class TransformerBlock:
    def __init__(self, d_model: int, n_heads: int, d_ff: int,
                 rng: np.random.Generator, dropout: float = 0.0,
                 causal: bool = False, activation: str = "gelu"):
        self.ln1 = LayerNorm(d_model)
        self.attention = MultiHeadSelfAttention(d_model, n_heads, rng,
                                                dropout=dropout, causal=causal)
        self.ln2 = LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, rng, activation=activation)
        self.resid_dropout1 = Dropout(dropout)
        self.resid_dropout2 = Dropout(dropout)

    def named_modules(self) -> dict:
        return {"ln1": self.ln1, "attn": self.attention,
                "ln2": self.ln2, "ffn": self.ffn}

    def forward(self, x: np.ndarray, train: bool = False,
                rng: np.random.Generator | None = None) -> np.ndarray:
        attn_out = self.attention.forward(self.ln1.forward(x), train=train, rng=rng)
        x = x + self.resid_dropout1.forward(attn_out, train=train, rng=rng)
        ffn_out = self.ffn.forward(self.ln2.forward(x))
        return x + self.resid_dropout2.forward(ffn_out, train=train, rng=rng)

    def backward(self, dy: np.ndarray) -> np.ndarray:
        # Second residual branch: out = x1 + drop(FFN(LN2(x1)))
        d_ffn = self.ln2.backward(self.ffn.backward(self.resid_dropout2.backward(dy)))
        dx1 = dy + d_ffn
        # First residual branch: x1 = x + drop(Attn(LN1(x)))
        d_attn = self.ln1.backward(
            self.attention.backward(self.resid_dropout1.backward(dx1)))
        return dx1 + d_attn
