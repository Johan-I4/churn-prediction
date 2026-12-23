"""Regresión logística desde cero con NumPy y descenso de gradiente.

Uso (compara contra scikit-learn con los mismos datos preprocesados):
    python -m src.logreg_scratch --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv

Se minimiza la log-loss media más la penalización L2:

    J(w, b) = -media(y·log p + (1 - y)·log(1 - p)) + (λ/2)·‖w‖²,   p = σ(Xw + b)
    dJ/dw   = Xᵀ(p - y) / n + λ·w
    dJ/db   = media(p - y)            (el intercepto no se penaliza)

scikit-learn minimiza la SUMA de la log-loss con peso C más ‖w‖²/2. Al dividir entre C·n queda la
misma función con λ = 1/(C·n): solo con esa equivalencia tiene sentido comparar probabilidades.
"""
from __future__ import annotations

import argparse

import numpy as np
from numpy.typing import ArrayLike
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split


def sigmoid(z: np.ndarray) -> np.ndarray:
    """σ(z) = 1 / (1 + e⁻ᶻ). Recorta z para que la exponencial no se desborde."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def equivalent_l2(C: float, n_samples: int) -> float:
    """λ que hace el problema idéntico al de `LogisticRegression(C=C)`: λ = 1/(C·n)."""
    return 1.0 / (C * n_samples)


class LogisticRegressionScratch:
    """Clasificador binario entrenado con descenso de gradiente sobre todos los datos.

    Cada iteración cuesta O(n·d) en tiempo y O(n + d) de memoria extra.
    """

    def __init__(self, lr: float = 0.1, n_iter: int = 2000, l2: float = 0.0) -> None:
        self.lr, self.n_iter, self.l2 = lr, n_iter, l2
        self.w_: np.ndarray | None = None
        self.b_: float = 0.0
        self.loss_history_: list[float] = []

    def fit(self, X: ArrayLike, y: ArrayLike) -> LogisticRegressionScratch:
        """Ajusta w y b, y guarda la función objetivo de cada iteración en loss_history_."""
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        n, d = X.shape
        self.w_, self.b_, self.loss_history_ = np.zeros(d), 0.0, []
        eps = 1e-12
        for _ in range(self.n_iter):
            p = sigmoid(X @ self.w_ + self.b_)
            loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
            penalty = 0.5 * self.l2 * float(self.w_ @ self.w_)
            self.loss_history_.append(float(loss) + penalty)
            error = p - y
            self.w_ -= self.lr * (X.T @ error / n + self.l2 * self.w_)
            self.b_ -= self.lr * error.mean()
        return self

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        """Probabilidad de la clase 1, con forma (n,)."""
        if self.w_ is None:
            raise RuntimeError("Primero hay que entrenar el modelo con fit().")
        return sigmoid(np.asarray(X, dtype=float) @ self.w_ + self.b_)


def main(argv: list[str] | None = None) -> None:
    from .data import DEFAULT_DATA_PATH, load_xy
    from .modeling import build_preprocessor

    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(DEFAULT_DATA_PATH))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    X, y = load_xy(args.data)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=args.seed)

    prep = build_preprocessor()
    Z_tr = prep.fit_transform(X_tr)  # se ajusta solo con train
    Z_te = prep.transform(X_te)

    # lr=0.6 es estable aquí: el límite es 2/L ≈ 1.04, con L = λmax(AᵀA/n)/4 (curvatura máxima)
    # y A = Z más una columna de unos, la del intercepto.
    scratch = LogisticRegressionScratch(lr=0.6, n_iter=5000, l2=equivalent_l2(1.0, len(Z_tr))).fit(Z_tr, y_tr)
    sk = LogisticRegression(max_iter=1000).fit(Z_tr, y_tr)

    auc_scratch = roc_auc_score(y_te, scratch.predict_proba(Z_te))
    auc_sk = roc_auc_score(y_te, sk.predict_proba(Z_te)[:, 1])
    gap = np.abs(scratch.predict_proba(Z_te) - sk.predict_proba(Z_te)[:, 1])
    print(f"Pérdida inicial: {scratch.loss_history_[0]:.4f} -> final: {scratch.loss_history_[-1]:.4f}")
    print(f"AUC NumPy: {auc_scratch:.4f} | AUC scikit-learn: {auc_sk:.4f} | diferencia: {abs(auc_scratch - auc_sk):.4f}")
    print(f"Diferencia de probabilidad por cliente: media {gap.mean():.5f}, máxima {gap.max():.5f}")


if __name__ == "__main__":
    main()
