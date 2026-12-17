# Research notes

Why this implementation looks the way it does, and where each piece comes
from. All sources are the original papers; URLs are the canonical arXiv /
publisher pages.

## Core architecture

- **Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser & Polosukhin
  (2017), "Attention Is All You Need", NeurIPS.**
  https://arxiv.org/abs/1706.03762
  Defines scaled dot-product attention `softmax(QK^T / sqrt(d_k)) V`,
  multi-head attention, position-wise feed-forward networks, residual
  connections around each sub-layer, sinusoidal positional encodings, and
  the `sqrt(d_k)` scaling that keeps dot products from growing with
  dimension (which would saturate the softmax and shrink gradients).
  This repo implements exactly one such block, plus embeddings and a
  classification head, so every mechanism stays inspectable.

- **Ba, Kiros & Hinton (2016), "Layer Normalization".**
  https://arxiv.org/abs/1607.06450
  Normalises each token's feature vector (not the batch), which is why it
  works for variable-length sequences and small batches.

- **Pre-norm vs post-norm.** The 2017 paper normalises *after* each
  residual addition (post-norm). Later work, e.g. Wang et al. (2019),
  "Learning Deep Transformer Models for Machine Translation"
  (https://arxiv.org/abs/1906.01787), and Xiong et al. (2020), "On Layer
  Normalization in the Transformer Architecture"
  (https://arxiv.org/abs/2002.04745), showed that moving LayerNorm
  *inside* the residual branch (pre-norm) gives cleaner gradient flow and
  removes the need for a long warm-up. With a single block either variant
  trains, but pre-norm is the modern default (GPT-2 onward), so it is used
  here and a final LayerNorm is added before the head.

## Components

- **Hendrycks & Gimpel (2016), "Gaussian Error Linear Units (GELUs)".**
  https://arxiv.org/abs/1606.08415
  The FFN activation. The tanh approximation is used because NumPy has no
  vectorised `erf` in its core namespace; its analytic derivative is
  implemented and finite-difference tested. ReLU is available as an option.

- **Srivastava, Hinton, Krizhevsky, Sutskever & Salakhutdinov (2014),
  "Dropout: A Simple Way to Prevent Neural Networks from Overfitting",
  JMLR.** https://jmlr.org/papers/v15/srivastava14a.html
  Inverted dropout is applied to attention weights and residual branches
  when `dropout > 0` (default off for the small reversal task, where the
  model must memorise a routing rule, not generalise over noisy features).

- **Glorot & Bengio (2010), "Understanding the difficulty of training deep
  feedforward neural networks", AISTATS.**
  https://proceedings.mlr.press/v9/glorot10a.html
  Xavier/Glorot uniform initialisation for all projection matrices.

- **Kingma & Ba (2014), "Adam: A Method for Stochastic Optimization".**
  https://arxiv.org/abs/1412.6980
  The optimiser, implemented from scratch with bias correction and a
  cosine learning-rate decay.

## Task design

Digit reversal is a standard diagnostic for sequence models: the target at
position `i` is the input at position `L-1-i`, so a model cannot solve it
with position-local features -- attention (or recurrence) must route
information across positions. That makes the learned attention map a
falsifiable artefact: a correct solution must show an anti-diagonal
pattern, which the preview figure checks directly. Train/validation/test
splits come from different random seeds, and both per-token and
exact-sequence accuracy are reported, since exact-sequence accuracy is the
stricter, more honest metric for sequence generation.

## What this is not

One block, `d_model=64`, no tokeniser, no masking of padding, no KV cache,
no mixed precision, and a synthetic task. It is a verified teaching-scale
implementation of the mechanism behind modern LLMs, not a language model.
