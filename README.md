# Transformer Block Lite

![Preview](assets/preview.png)

A complete transformer block implemented from scratch in pure Python + NumPy -- multi-head self-attention, residual connections, LayerNorm, a GELU feed-forward network, and sinusoidal positional encoding, with a hand-written backward pass for every component and no deep-learning framework. It is trained end-to-end on a measurable sequence task (reversing 8-digit sequences) and reaches **100.00% per-token and 100.00% exact-sequence accuracy on 1,024 held-out test sequences**, with the learned attention map showing the expected anti-diagonal routing pattern (right panel above).

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

**Skills:** Python, NumPy, transformer architecture, multi-head self-attention, manual backpropagation, gradient checking (finite differences), Adam optimisation, LayerNorm, positional encoding, sequence modelling, unit testing, reproducible ML experiments, data visualisation (matplotlib).

## Why this project

Calling `nn.TransformerEncoderLayer` proves you can use an API. Deriving and implementing the forward *and* backward passes -- softmax Jacobian, LayerNorm gradients, attention head splitting/merging, embedding scatter-add -- and then proving them correct with finite-difference gradient checks proves you understand the mechanism behind modern LLMs. Every gradient in this repo is verified numerically, and the training result is checked on genuinely held-out data (different random seed) with the strict exact-sequence metric, not just per-token accuracy.

## Results (verified, deterministic seed 42)

Task: given 8 random digits, output the reversed sequence at the same positions (`61826409 -> 90462816`). Solving it requires attention to route output position `i` to input position `7-i`; position-local features cannot solve it.

| Metric | Value |
| --- | --- |
| Parameters | 34,890 (d_model=64, 4 heads, d_ff=128, 1 block) |
| Training data | 4,096 sequences (validation 1,024, test 1,024, disjoint seeds) |
| Epochs | 20 (Adam, lr 3e-3 cosine decay, batch 64) |
| Validation token accuracy | 86.66% after epoch 1 -> 100.00% by epoch 5 |
| **Held-out test token accuracy** | **100.00%** (8,192 / 8,192 tokens) |
| **Held-out test exact-sequence accuracy** | **100.00%** (1,024 / 1,024 sequences) |
| Held-out test loss | 0.0001 |
| Gradient check | 125 entries across every parameter tensor, max relative error 1.11e-05 |

Full console output of the canonical run: [`examples/sample_output.txt`](examples/sample_output.txt). The preview figure is generated from that same deterministic run by [`scripts/make_preview.py`](scripts/make_preview.py) -- loss/accuracy curves plus the mean attention heatmap, whose anti-diagonal (weights 0.64-0.88 on the mirrored positions) confirms the model learned the intended routing.

## Architecture

```text
tokens
  -> token embedding + sinusoidal positional encoding
  -> TransformerBlock (pre-norm):
       x = x + Dropout(MultiHeadSelfAttention(LayerNorm(x)))
       x = x + Dropout(FeedForward-GELU(LayerNorm(x)))
  -> final LayerNorm -> linear head -> per-position logits
```

- **Multi-head self-attention** (`attention.py`): scaled dot-product attention `softmax(QK^T / sqrt(d_k)) V`, 4 heads, optional causal (decoder-style) mask, optional dropout on attention weights, last attention map retained for inspection.
- **LayerNorm, GELU/ReLU FFN, dropout, positional encoding** (`layers.py`): each with analytic backward; GELU uses the tanh approximation with its exact derivative.
- **Manual backpropagation** through the whole model including the embedding (scatter-add), verified by `gradcheck` against central finite differences.
- **Adam** (`optim.py`) implemented from scratch with bias correction; cosine learning-rate schedule in the training loop.
- Pre-norm residual layout (modern variant of Vaswani et al. 2017) -- rationale and sources in [`docs/RESEARCH.md`](docs/RESEARCH.md).

## Quick start

Requires Python 3.10+ and NumPy (matplotlib only to regenerate the preview).

```bash
pip install -r requirements.txt

# Train on digit reversal, save weights + metrics to artifacts/
PYTHONPATH=src python3 -m transformer_block_lite train --epochs 20

# Evaluate saved weights on held-out validation/test splits
PYTHONPATH=src python3 -m transformer_block_lite evaluate

# Reverse one sequence with the trained model
PYTHONPATH=src python3 -m transformer_block_lite demo --sequence 31415926

# Finite-difference check of every gradient
PYTHONPATH=src python3 -m transformer_block_lite gradcheck

# Or run the full worked example (gradcheck + training + attention map)
python3 examples/train_reversal.py
```

## Tests

```bash
python3 -m unittest discover -s tests -v
```

18 tests covering: softmax stability, attention weight distributions, causal masking, positional encoding values, block shapes, full-model gradient checks (plain, causal, and ReLU variants), GELU derivative vs finite differences, LayerNorm statistics, dataset/split correctness, short-run learning (>95% validation token accuracy within 6 epochs), training determinism, and save/load round-trip.

## Repository layout

```text
src/transformer_block_lite/
  layers.py     LayerNorm, FFN (GELU/ReLU), dropout, positional encoding
  attention.py  multi-head self-attention (+ causal mask)
  block.py      pre-norm transformer block with residual connections
  model.py      embedding + block + head, cross-entropy, evaluate/save/load
  data.py       reversal/copy tasks, disjoint train/val/test splits
  optim.py      Adam + finite-difference gradcheck
  train.py      mini-batch training loop, cosine LR schedule
  cli.py        train / evaluate / gradcheck / demo commands
examples/       worked example + captured real output
scripts/        preview figure generation from a real run
docs/           RESEARCH.md -- sources and design rationale
tests/          unittest suite
assets/         preview.png (generated, numbers match the run above)
```

## Limitations

One block at teaching scale (`d_model=64`), synthetic task, no tokeniser, padding mask, KV cache, or mixed precision. The 100% score reflects that reversal is a clean routing rule a single attention layer can represent exactly -- it demonstrates correct implementation and learning, not language-modelling ability. Training time varies with hardware; the captured sample output records the run it came from.

## References

Vaswani et al. (2017) *Attention Is All You Need*; Ba, Kiros & Hinton (2016) *Layer Normalization*; Hendrycks & Gimpel (2016) *GELUs*; Kingma & Ba (2014) *Adam*; Glorot & Bengio (2010); Srivastava et al. (2014) *Dropout*. Full citations with URLs: [`docs/RESEARCH.md`](docs/RESEARCH.md).

## License

MIT -- see [LICENSE](LICENSE).
