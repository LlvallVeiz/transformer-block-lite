"""Train the single transformer block on digit reversal and inspect it.

Run from the repository root:
    python3 examples/train_reversal.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from transformer_block_lite import gradcheck, make_reversal_dataset, train_model
from transformer_block_lite import TransformerBlockLite


def main() -> None:
    # 1) Prove the hand-written backward pass before trusting training.
    tiny = TransformerBlockLite(vocab_size=5, max_len=8, d_model=8,
                                n_heads=2, d_ff=16, seed=7)
    tokens, targets = make_reversal_dataset(2, length=4, vocab_size=5, seed=3)
    report = gradcheck(tiny, tokens, targets)
    print(f"gradcheck: {report['entries_checked']} entries, "
          f"max relative error {report['max_relative_error']:.3e} "
          f"(worst: {report['worst_parameter']})")

    # 2) Train the canonical model (deterministic: seed 42).
    result = train_model(epochs=20, seed=42, verbose=True)
    model, test = result["model"], result["test"]
    print(f"parameters: {result['config']['parameters']:,}")
    print(f"training time: {result['seconds']:.1f}s")
    print(f"held-out test: loss={test['loss']:.4f}  "
          f"token accuracy={test['token_accuracy']:.4f}  "
          f"exact-sequence accuracy={test['exact_accuracy']:.4f}")

    # 3) Show predictions on unseen test sequences.
    x_test, y_test = result["splits"]["test"]
    predictions = model.predict(x_test[:5])
    print("\nunseen examples (input -> predicted | expected):")
    for i in range(5):
        print("  " + "".join(map(str, x_test[i])) + " -> "
              + "".join(map(str, predictions[i])) + " | "
              + "".join(map(str, y_test[i])))

    # 4) The learned attention map should be an anti-diagonal: output
    #    position i reads input position L-1-i.
    model.forward(x_test[:1])
    attention = model.block.attention.last_attention[0].mean(axis=0)
    print("\nmean attention weights (rows=output pos, cols=input pos):")
    for row in attention:
        print("  " + " ".join(f"{value:.2f}" for value in row))


if __name__ == "__main__":
    main()
