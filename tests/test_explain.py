import math

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.explain import (
    UnsupportedModelError,
    contribution_matrix,
    explain_customer,
    group_factors,
    retrieval_query,
    top_factors,
)
from src.modeling import build_pipeline
from src.schemas import INTERNET_ADDONS, CustomerFeatures

VALID = CustomerFeatures.model_config["json_schema_extra"]["example"]


@pytest.fixture(scope="module")
def pipeline(model_path):
    return joblib.load(model_path)["pipeline"]


def test_contributions_reproduce_the_model_probability(pipeline, xy):
    """Identidad exacta: sigmoide(intercepto + suma de contribuciones) == predict_proba."""
    X, _ = xy
    for i in (0, 1, 7, 42, 300):
        row = X.iloc[[i]]
        explanation = explain_customer(pipeline, row)
        expected = float(pipeline.predict_proba(row)[0, 1])
        assert explanation.probability == pytest.approx(expected, abs=1e-9)


def test_identity_holds_for_the_api_example(pipeline):
    row = pd.DataFrame([VALID])
    explanation = explain_customer(pipeline, row)
    assert explanation.probability == pytest.approx(float(pipeline.predict_proba(row)[0, 1]), abs=1e-9)


def test_one_factor_per_variable(pipeline):
    explanation = explain_customer(pipeline, pd.DataFrame([VALID]))
    features = [f.feature for f in explanation.factors]
    assert len(features) == len(set(features)) == 22  # 7 numéricas + 15 categóricas


def test_factors_are_sorted_and_effect_matches_sign(pipeline):
    factors = explain_customer(pipeline, pd.DataFrame([VALID])).factors
    magnitudes = [abs(f.contribution) for f in factors]
    assert magnitudes == sorted(magnitudes, reverse=True)
    for f in factors:
        assert f.effect == ("aumenta" if f.contribution > 0 else "reduce")


def test_categorical_factor_carries_the_customer_value(pipeline):
    factors = {f.feature: f for f in explain_customer(pipeline, pd.DataFrame([VALID])).factors}
    assert factors["Contract"].value == "Month-to-month"
    assert factors["tenure"].value == "5"


def test_top_factors_split_by_sign(pipeline):
    explanation = explain_customer(pipeline, pd.DataFrame([VALID]))
    up, down = top_factors(explanation, k=3)
    assert len(up) <= 3 and len(down) <= 3
    assert all(f.contribution > 0 for f in up)
    assert all(f.contribution < 0 for f in down)


def test_non_logistic_model_is_rejected(xy):
    X, y = xy
    forest = build_pipeline(RandomForestClassifier(n_estimators=10, random_state=0)).fit(X, y)
    with pytest.raises(UnsupportedModelError, match="regresión logística"):
        explain_customer(forest, X.iloc[[0]])


def test_retrieval_query_uses_labels_and_values(pipeline):
    up, _ = top_factors(explain_customer(pipeline, pd.DataFrame([VALID])), k=2)
    query = retrieval_query(up)
    assert all(f.value in query for f in up if not f.components)
    assert not math.isnan(len(query))


# --------------------------------------------------------------- agrupación de variables redundantes
def test_grouping_keeps_the_total_contribution(pipeline, xy):
    """Agrupar solo cambia cómo se presenta: la suma, y por tanto la probabilidad, es la misma."""
    X, _ = xy
    explanation = explain_customer(pipeline, X.iloc[[3]])
    grouped = group_factors(explanation.factors)
    assert sum(f.contribution for f in grouped) == pytest.approx(
        sum(f.contribution for f in explanation.factors), abs=1e-12
    )


def test_redundant_variables_are_shown_as_one_factor(pipeline):
    grouped = {f.feature: f for f in group_factors(explain_customer(pipeline, pd.DataFrame([VALID])).factors)}
    assert set(grouped) == {
        "tenure_group", "services_group", "Contract", "PaymentMethod", "PaperlessBilling",
        "SeniorCitizen", "gender", "Partner", "Dependents",
    }
    tenure = grouped["tenure_group"]
    assert {c.feature for c in tenure.components} == {
        "tenure", "is_new_customer", "monthly_per_tenure", "TotalCharges",
    }
    assert tenure.contribution == pytest.approx(sum(c.contribution for c in tenure.components))
    assert tenure.value == "5 meses"
    assert grouped["services_group"].value == "Fiber optic, 4 servicios, cargo mensual 95.5"
    assert grouped["Contract"].components == ()


def test_services_value_for_a_customer_without_internet(pipeline):
    addons = dict.fromkeys(INTERNET_ADDONS, "No internet service")
    row = pd.DataFrame([{**VALID, "InternetService": "No", **addons, "MonthlyCharges": 20.0}])
    grouped = {f.feature: f for f in group_factors(explain_customer(pipeline, row).factors)}
    assert grouped["services_group"].value == "Sin internet, 1 servicio, cargo mensual 20"


def test_top_factors_never_repeats_a_redundant_group(pipeline, xy):
    X, _ = xy
    for i in range(20):
        up, down = top_factors(explain_customer(pipeline, X.iloc[[i]]), k=9)
        features = [f.feature for f in up + down]
        assert len(features) == len(set(features))
        assert not {"tenure", "TotalCharges", "MonthlyCharges", "OnlineSecurity"} & set(features)


def test_retrieval_query_uses_one_representative_variable_per_group(pipeline):
    """Con todas las variables del grupo, casi siempre ganaba el fragmento que las enumera."""
    up, down = top_factors(explain_customer(pipeline, pd.DataFrame([VALID])), k=9)
    query = retrieval_query(up + down)
    assert "InternetService Fiber optic" in query and "tenure 5" in query
    assert "MonthlyCharges" not in query and "TotalCharges" not in query


def test_contribution_matrix_reproduces_every_probability(pipeline, xy):
    """La misma identidad exacta, para todos los clientes a la vez."""
    X, _ = xy
    contributions = contribution_matrix(pipeline, X)
    logit = pipeline.named_steps["model"].intercept_[0] + contributions.sum(axis=1)
    assert contributions.shape == (len(X), 22)
    assert (1 / (1 + np.exp(-logit))).to_numpy() == pytest.approx(pipeline.predict_proba(X)[:, 1], abs=1e-9)
