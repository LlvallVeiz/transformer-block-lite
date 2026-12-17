"""transformer-block-lite: one transformer block from scratch in NumPy."""

from .attention import MultiHeadSelfAttention, softmax
from .block import TransformerBlock
from .data import make_copy_dataset, make_reversal_dataset, make_splits
from .layers import (Dropout, FeedForward, LayerNorm, gelu,
                     sinusoidal_positional_encoding)
from .model import TransformerBlockLite
from .optim import Adam, gradcheck
from .train import train_model

__all__ = [
    "Adam", "Dropout", "FeedForward", "LayerNorm", "MultiHeadSelfAttention",
    "TransformerBlock", "TransformerBlockLite", "gelu", "gradcheck",
    "make_copy_dataset", "make_reversal_dataset", "make_splits", "softmax",
    "sinusoidal_positional_encoding", "train_model",
]
__version__ = "1.0.0"
