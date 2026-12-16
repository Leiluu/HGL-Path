"""Few-shot logistic feature calibration and calibration metrics."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.optimize import minimize


@dataclass
class LogisticCalibrator:
    """L2-regularised logistic regression used for few-shot score calibration."""

    l2: float = 1.0
    max_iter: int = 200
    w: Optional[np.ndarray] = None
    b: float = 0.0
    mean: Optional[np.ndarray] = None
    std: Optional[np.ndarray] = None

    def _standardise(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.std

    def fit(self, X: np.ndarray, y: np.ndarray, balanced: bool = True) -> "LogisticCalibrator":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)
        self.std[self.std < 1e-8] = 1.0
        Z = self._standardise(X)
        n, d = Z.shape
        # balanced class weights
        if balanced:
            pos = max(y.sum(), 1.0)
            neg = max(n - pos, 1.0)
            sw = np.where(y > 0.5, n / (2 * pos), n / (2 * neg))
        else:
            sw = np.ones(n)

        def loss(theta: np.ndarray) -> float:
            w, b = theta[:d], theta[d]
            z = Z @ w + b
            # numerically stable log-loss
            ll = np.where(z >= 0, z + np.log1p(np.exp(-z)), np.log1p(np.exp(z)))
            reg = 0.5 * self.l2 * np.dot(w, w)
            return float(np.sum(sw * (ll - y * z)) / n + reg / n)

        def grad(theta: np.ndarray) -> np.ndarray:
            w, b = theta[:d], theta[d]
            p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w + b, -40, 40)))
            diff = sw * (p - y) / n
            gw = Z.T @ diff + self.l2 * w / n
            gb = float(np.sum(diff))
            return np.concatenate([gw, [gb]])

        theta0 = np.zeros(d + 1)
        res = minimize(loss, theta0, jac=grad, method="L-BFGS-B", options={"maxiter": self.max_iter})
        self.w = res.x[:d]
        self.b = float(res.x[d])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Z = self._standardise(np.asarray(X, dtype=np.float64))
        z = Z @ self.w + self.b
        return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))

    def to_dict(self) -> Dict:
        return {
            "w": self.w.tolist(),
            "b": self.b,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "l2": self.l2,
        }

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=1)

    @classmethod
    def load(cls, path: str) -> "LogisticCalibrator":
        with open(path, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        c = cls(l2=d.get("l2", 1.0))
        c.w = np.array(d["w"])
        c.b = float(d["b"])
        c.mean = np.array(d["mean"])
        c.std = np.array(d["std"])
        return c


def expected_calibration_error(y_true: Sequence[float], y_prob: Sequence[float], n_bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if len(y_true) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi) if i < n_bins - 1 else (y_prob >= lo) & (y_prob <= hi)
        if not mask.any():
            continue
        conf = y_prob[mask].mean()
        acc = y_true[mask].mean()
        ece += (mask.sum() / len(y_true)) * abs(conf - acc)
    return float(ece)


def brier_score(y_true: Sequence[float], y_prob: Sequence[float]) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    return float(np.mean((y_true - y_prob) ** 2)) if len(y_true) else 0.0


def risk_coverage_auc(y_true: Sequence[float], y_prob: Sequence[float]) -> float:
    """Area under the risk-coverage curve (lower is better)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if len(y_true) == 0:
        return 0.0
    order = np.argsort(-y_prob)
    y = y_true[order]
    risk = np.cumsum(1.0 - y) / np.arange(1, len(y) + 1)
    return float(risk.mean())
