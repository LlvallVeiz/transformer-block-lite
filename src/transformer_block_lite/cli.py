"""Command line interface: train / evaluate / gradcheck / demo.

Examples (from the repository root):
    PYTHONPATH=src python3 -m transformer_block_lite train --epochs 20
    PYTHONPATH=src python3 -m transformer_block_lite evaluate
    PYTHONPATH=src python3 -m transformer_block_lite gradcheck
    PYTHONPATH=src python3 -m transformer_block_lite demo --sequence 31415926
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .data import make_reversal_dataset, make_splits
from .model import TransformerBlockLite
from .optim import gradcheck as run_gradcheck
from .train import train_model

DEFAULT_WEIGHTS = os.path.join("artifacts", "model.npz")
DEFAULT_METRICS = os.path.join("artifacts", "metrics.json")


def _load_model(weights: str) -> TransformerBlockLite:
    if not os.path.exists(weights):
        raise SystemExit(f"weights not found: {weights}\n"
                         "Train first: python3 -m transformer_block_lite train")
    model = TransformerBlockLite()
    model.load(weights)
    return model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="transformer-block-lite",
                                     description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="train on the reversal task")
    p_train.add_argument("--epochs", type=int, default=20)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--lr", type=float, default=3e-3)
    p_train.add_argument("--length", type=int, default=8)
    p_train.add_argument("--task", choices=["reversal", "copy"], default="reversal")
    p_train.add_argument("--weights", default=DEFAULT_WEIGHTS)
    p_train.add_argument("--metrics", default=DEFAULT_METRICS)

    p_eval = sub.add_parser("evaluate", help="evaluate saved weights on held-out data")
    p_eval.add_argument("--weights", default=DEFAULT_WEIGHTS)
    p_eval.add_argument("--seed", type=int, default=42)
    p_eval.add_argument("--length", type=int, default=8)

    sub.add_parser("gradcheck", help="finite-difference check of every gradient")

    p_demo = sub.add_parser("demo", help="reverse one digit sequence")
    p_demo.add_argument("--sequence", default="31415926")
    p_demo.add_argument("--weights", default=DEFAULT_WEIGHTS)

    args = parser.parse_args(argv)

    if args.command == "train":
        result = train_model(epochs=args.epochs, seed=args.seed, lr=args.lr,
                             length=args.length, task=args.task, verbose=True)
        os.makedirs(os.path.dirname(args.weights) or ".", exist_ok=True)
        result["model"].save(args.weights)
        metrics = {"config": result["config"], "test": result["test"],
                   "seconds": round(result["seconds"], 2),
                   "final_val_token_accuracy":
                       result["history"]["val_token_accuracy"][-1]}
        with open(args.metrics, "w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2)
        print(f"test loss={result['test']['loss']:.4f}  "
              f"test token accuracy={result['test']['token_accuracy']:.4f}  "
              f"test exact-sequence accuracy={result['test']['exact_accuracy']:.4f}")
        print(f"saved weights to {args.weights} and metrics to {args.metrics}")
        return 0

    if args.command == "evaluate":
        model = _load_model(args.weights)
        splits = make_splits(length=args.length, seed=args.seed)
        for name in ("val", "test"):
            scores = model.evaluate(*splits[name])
            print(f"{name}: loss={scores['loss']:.4f}  "
                  f"token_accuracy={scores['token_accuracy']:.4f}  "
                  f"exact_accuracy={scores['exact_accuracy']:.4f}")
        return 0

    if args.command == "gradcheck":
        model = TransformerBlockLite(vocab_size=5, max_len=8, d_model=8,
                                     n_heads=2, d_ff=16, seed=7)
        tokens, targets = make_reversal_dataset(2, length=4, vocab_size=5, seed=3)
        report = run_gradcheck(model, tokens, targets)
        print(f"entries checked: {report['entries_checked']}")
        print(f"max relative error: {report['max_relative_error']:.3e} "
              f"(worst: {report['worst_parameter']})")
        return 0 if report["max_relative_error"] < 5e-5 else 1

    if args.command == "demo":
        digits = [int(ch) for ch in args.sequence.strip() if ch.isdigit()]
        if not digits or len(digits) > 16:
            raise SystemExit("--sequence must be 1-16 digits")
        model = _load_model(args.weights)
        tokens = np.array([digits])
        prediction = model.predict(tokens)[0].tolist()
        print("input:     ", "".join(map(str, digits)))
        print("expected:  ", "".join(map(str, digits[::-1])))
        print("predicted: ", "".join(map(str, prediction)))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
