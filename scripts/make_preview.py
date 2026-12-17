"""Regenerate assets/preview.png from a real, deterministic training run.

Trains the canonical model (seed 42, 20 epochs -- identical to
examples/train_reversal.py), then plots train/validation curves and the
learned attention heatmap. Every number in the figure comes from that run.

    python3 scripts/make_preview.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from transformer_block_lite import train_model


def main() -> None:
    result = train_model(epochs=20, seed=42, verbose=True)
    model, history, test = result["model"], result["history"], result["test"]
    x_test, _ = result["splits"]["test"]
    model.forward(x_test[:1])
    attention = model.block.attention.last_attention[0].mean(axis=0)
    example_in = "".join(map(str, x_test[0]))
    example_out = "".join(map(str, model.predict(x_test[:1])[0]))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    fig.suptitle("Transformer Block Lite (NumPy only) - digit reversal, "
                 f"held-out token acc {test['token_accuracy'] * 100:.2f}%, "
                 f"exact-sequence acc {test['exact_accuracy'] * 100:.2f}%",
                 fontsize=12, fontweight="bold")

    axes[0].plot(history["epoch"], history["train_loss"], label="train loss")
    axes[0].plot(history["epoch"], history["val_loss"], label="validation loss")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("cross-entropy")
    axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(history["epoch"],
                 np.array(history["val_token_accuracy"]) * 100,
                 label="token accuracy")
    axes[1].plot(history["epoch"],
                 np.array(history["val_exact_accuracy"]) * 100,
                 label="exact-sequence accuracy")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("validation accuracy (%)")
    axes[1].set_ylim(0, 101); axes[1].set_title("Validation accuracy")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    image = axes[2].imshow(attention, cmap="viridis", vmin=0, vmax=1)
    axes[2].set_xlabel("input position"); axes[2].set_ylabel("output position")
    axes[2].set_title(f"Mean attention\n{example_in} -> {example_out}")
    axes[2].set_xticks(range(8)); axes[2].set_yticks(range(8))
    for i in range(8):
        for j in range(8):
            if attention[i, j] > 0.05:
                axes[2].text(j, i, f"{attention[i, j]:.2f}", ha="center",
                             va="center", fontsize=7,
                             color="white" if attention[i, j] < 0.6 else "black")
    fig.colorbar(image, ax=axes[2], shrink=0.85)

    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "..", "assets", "preview.png")
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")
    print(f"test loss={test['loss']:.4f} token_accuracy={test['token_accuracy']:.4f} "
          f"exact_accuracy={test['exact_accuracy']:.4f} "
          f"seconds={result['seconds']:.1f} "
          f"parameters={result['config']['parameters']}")


if __name__ == "__main__":
    main()
