"""Pruebas de los supuestos de costos: punto de equilibrio, sensibilidad y regla simple."""
import json

import numpy as np
import pandas as pd
import pytest

from src.evaluate import (
    break_even_success_rate,
    cost_threshold,
    net_benefit,
    rule_baseline,
    sensitivity,
)
from src.train import to_json

# 4 contactados con umbral 0.5: 3 se iban de verdad y 1 no.
Y = np.array([1, 1, 1, 0, 0, 1])
PROBA = np.array([0.9, 0.8, 0.7, 0.6, 0.2, 0.1])


def test_cost_threshold_is_cost_over_expected_value():
    assert cost_threshold(500, 50, 0.3) == pytest.approx(1 / 3)


def test_cost_threshold_never_exceeds_one():
    assert cost_threshold(500, 50, 0.05) == 1.0  # la oferta cuesta más de lo que puede salvar
    assert cost_threshold(500, 50, 0.0) == 1.0


def test_break_even_success_rate_makes_net_benefit_zero():
    rate = break_even_success_rate(Y, PROBA, 0.5, value_lost=500, offer_cost=50)
    assert rate == pytest.approx(4 * 50 / (3 * 500))
    assert net_benefit(Y, PROBA, 0.5, 500, 50, rate) == pytest.approx(0)


def test_break_even_is_infinite_without_true_positives():
    assert break_even_success_rate([0, 0], [0.9, 0.9], 0.5) == float("inf")


def test_infinite_break_even_is_saved_as_null_because_json_has_no_infinity():
    assert json.loads(to_json({"a": [float("inf"), 0.5], "b": {"c": float("nan")}})) == {"a": [None, 0.5], "b": {"c": None}}


def test_sensitivity_compares_fixed_and_recomputed_threshold():
    table = sensitivity(Y, PROBA, threshold=0.5, success_rates=(0.1, 0.3))
    assert table["success_rate"].tolist() == [0.1, 0.3]
    # s = 0.1, umbral fijo: 3 * 0.1 * 500 - 4 * 50 = -50
    assert table.loc[0, "net_benefit_fixed"] == pytest.approx(-50)
    # s = 0.1, umbral recalculado = 1: no se contacta a nadie
    assert table.loc[0, "threshold_recomputed"] == 1.0
    assert table.loc[0, "net_benefit_recomputed"] == 0
    # s = 0.3: 3 * 0.3 * 500 - 4 * 50 = 250 con ambos umbrales (0.5 y 1/3)
    assert table.loc[1, "net_benefit_fixed"] == pytest.approx(250)
    assert table.loc[1, "net_benefit_recomputed"] == pytest.approx(250)


def test_rule_baseline_flags_only_monthly_fiber_customers():
    customers = pd.DataFrame(
        {
            "Contract": ["Month-to-month", "Month-to-month", "One year"],
            "InternetService": ["Fiber optic", "DSL", "Fiber optic"],
        }
    )
    assert rule_baseline(customers).tolist() == [1.0, 0.0, 0.0]
