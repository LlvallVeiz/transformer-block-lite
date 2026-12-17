"""Adam optimiser and a finite-difference gradient checker, from scratch."""
from __future__ import annotations

import numpy as np


class Adam:
    """Adam (Kingma & Ba, 2014) over a flat dict of parameter arrays.

    Updates are in place, so the model's own arrays stay authoritative.
    """

    def __init__(self, params: dict[str, np.ndarray], lr: float = 3e-3,
                 betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0):
        self.params = params
        self.lr, self.betas, self.eps = lr, betas, eps
        self.weight_decay = weight_decay
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.step_count = 0

    def step(self, grads: dict[str, np.ndarray], lr: float | None = None) -> None:
        lr = self.lr if lr is None else lr
        self.step_count += 1
        b1, b2 = self.betas
        for name, param in self.params.items():
            grad = grads[name]
            if self.weight_decay:
                grad = grad + self.weight_decay * param
            self.m[name] = b1 * self.m[name] + (1 - b1) * grad
            self.v[name] = b2 * self.v[name] + (1 - b2) * grad ** 2
            m_hat = self.m[name] / (1 - b1 ** self.step_count)
            v_hat = self.v[name] / (1 - b2 ** self.step_count)
            param -= lr * m_hat / (np.sqrt(v_hat) + self.eps)


def gradcheck(model, tokens: np.ndarray, targets: np.ndarray,
              eps: float = 1e-5, max_per_param: int = 6,
              seed: int = 0) -> dict:
    """Compare analytic grads with central finite differences.

    Checks a deterministic sample of entries from *every* parameter tensor
    (embedding, attention, LayerNorm, FFN, head) and reports the worst
    relative error. Dropout must be off for a meaningful check.
    """
    rng = np.random.default_rng(seed)
    model.loss_and_grads(tokens, targets, train=False)
    analytic = {k: v.copy() for k, v in model.grads().items()}
    worst, worst_name, checked = 0.0, "", 0
    for name, param in model.params().items():
        flat_idx = rng.choice(param.size,
                              size=min(max_per_param, param.size), replace=False)
        for idx in flat_idx:
            original = param.flat[idx]
            param.flat[idx] = original + eps
            loss_plus = model.loss_and_grads(tokens, targets, train=False)
            param.flat[idx] = original - eps
            loss_minus = model.loss_and_grads(tokens, targets, train=False)
            param.flat[idx] = original
            numeric = (loss_plus - loss_minus) / (2 * eps)
            exact = analytic[name].flat[idx]
            # Absolute floor: some gradients are exactly zero by symmetry
            # (e.g. the key bias bk -- softmax is invariant to a constant
            # shift of all scores), where a pure relative error would only
            # measure finite-difference round-off (~1e-7 here).
            rel = abs(numeric - exact) / max(1e-6, abs(numeric) + abs(exact))
            checked += 1
            if rel > worst:
                worst, worst_name = float(rel), name
    # Restore analytic grads for the unperturbed parameters.
    model.loss_and_grads(tokens, targets, train=False)
    return {"max_relative_error": worst, "worst_parameter": worst_name,
            "entries_checked": checked}
