"""Métricas y elección del umbral con un supuesto de costos."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def net_benefit(
    y_true: ArrayLike,
    proba: ArrayLike,
    threshold: float,
    value_lost: float = 500.0,
    offer_cost: float = 50.0,
    success_rate: float = 0.3,
) -> float:
    """Beneficio neto total de contactar a quienes tienen proba >= umbral.

    - Cada cliente contactado cuesta `offer_cost`.
    - Si realmente se iba (verdadero positivo), la oferta lo retiene con
      probabilidad `success_rate` y se evita perder `value_lost`.
    """
    y_true = np.asarray(y_true)
    contacted = np.asarray(proba) >= threshold
    true_pos = int((contacted & (y_true == 1)).sum())
    return true_pos * success_rate * value_lost - int(contacted.sum()) * offer_cost


def pick_threshold(y_true: ArrayLike, proba: ArrayLike, **cost_kwargs: float) -> tuple[float, pd.DataFrame]:
    """Busca el umbral que maximiza el beneficio neto. Devuelve (umbral, tabla)."""
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    rows = [(t, net_benefit(y_true, proba, t, **cost_kwargs)) for t in grid]
    table = pd.DataFrame(rows, columns=["threshold", "net_benefit"])
    best = table.loc[table["net_benefit"].idxmax(), "threshold"]
    return float(best), table


def cost_threshold(value_lost: float = 500.0, offer_cost: float = 50.0, success_rate: float = 0.3) -> float:
    """Umbral teórico C / (s·V): contactar conviene solo si p·s·V - C > 0.

    Se limita a 1.0: si la oferta cuesta más de lo que puede salvar, no se contacta a nadie.
    """
    expected_value = success_rate * value_lost
    return min(offer_cost / expected_value, 1.0) if expected_value > 0 else 1.0


def break_even_success_rate(
    y_true: ArrayLike,
    proba: ArrayLike,
    threshold: float,
    value_lost: float = 500.0,
    offer_cost: float = 50.0,
) -> float:
    """Tasa de éxito `s` con la que la campaña ni gana ni pierde: contactados·C / (TP·V)."""
    contacted = np.asarray(proba) >= threshold
    true_pos = int((contacted & (np.asarray(y_true) == 1)).sum())
    if true_pos == 0:
        return float("inf")
    return float(contacted.sum() * offer_cost / (true_pos * value_lost))


def sensitivity(
    y_true: ArrayLike,
    proba: ArrayLike,
    threshold: float,
    success_rates: Sequence[float] = (0.10, 0.15, 0.20, 0.30, 0.40),
    value_lost: float = 500.0,
    offer_cost: float = 50.0,
) -> pd.DataFrame:
    """Beneficio neto simulado si la oferta retiene más o menos de lo supuesto.

    Compara dejar fijo el umbral ya elegido contra recalcularlo con `cost_threshold`.
    """
    rows = []
    for rate in success_rates:
        recomputed = cost_threshold(value_lost, offer_cost, rate)
        rows.append(
            {
                "success_rate": rate,
                "net_benefit_fixed": net_benefit(y_true, proba, threshold, value_lost, offer_cost, rate),
                "threshold_recomputed": recomputed,
                "net_benefit_recomputed": net_benefit(
                    y_true, proba, recomputed, value_lost, offer_cost, rate
                ),
            }
        )
    return pd.DataFrame(rows)


def calibration_summary(
    y_true: ArrayLike, proba: ArrayLike, threshold: float, half_width: float = 0.10
) -> dict:
    """¿Se puede leer la probabilidad como una frecuencia real?

    - Brier: promedio de (p - y)², menor es mejor. Se compara con predecir siempre la tasa media.
    - near_threshold: predicho contra observado en threshold ± half_width, la zona donde un error
      de calibración cambia la decisión de contactar.
    """
    y, p = np.asarray(y_true), np.asarray(proba)
    low, high = round(threshold - half_width, 4), round(threshold + half_width, 4)
    near = (p >= low) & (p <= high)
    n = int(near.sum())
    return {
        "brier": float(brier_score_loss(y, p)),
        "brier_base_rate": float(brier_score_loss(y, np.full(len(y), y.mean()))),
        "near_threshold": {
            "low": low,
            "high": high,
            "n": n,
            "mean_predicted": float(p[near].mean()) if n else None,
            "observed_rate": float(y[near].mean()) if n else None,
        },
    }


def rule_baseline(customers: pd.DataFrame) -> np.ndarray:
    """Regla de negocio sin modelo: 1.0 a los clientes mes a mes con fibra óptica, 0.0 al resto.

    Equivale a un `WHERE` en SQL. Se devuelve como "probabilidad" para usar `net_benefit`.
    """
    flagged = (customers["Contract"] == "Month-to-month") & (customers["InternetService"] == "Fiber optic")
    return flagged.to_numpy(dtype=float)


def classification_summary(y_true: ArrayLike, proba: ArrayLike, threshold: float) -> dict:
    """Métricas en test a un umbral dado."""
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
