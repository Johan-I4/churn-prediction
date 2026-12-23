"""Explicación local exacta de una predicción de regresión logística.

En una regresión logística el log-odds de un cliente es:

    logit = intercepto + suma(coeficiente_i * valor_transformado_i)

así que cada término es la contribución exacta de esa variable. No es SHAP ni una
aproximación: la identidad se comprueba en las pruebas (la suma reproduce `predict_proba`).

Interpretación de las contribuciones:
- Variables numéricas: están estandarizadas, la contribución es respecto al promedio del train.
- Variables categóricas: solo aporta la categoría que tiene el cliente (las demás valen 0).
- Son asociaciones del modelo, no causas.

La suma es exacta, pero el reparto entre variables que miden lo mismo no significa nada por separado:
el cargo mensual se deduce casi por completo de los servicios (R² = 0.999) y el cargo total de
antigüedad × cargo mensual (R² = 0.999). Por eso `top_factors` las presenta sumadas (`FACTOR_GROUPS`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .features import SERVICE_COLUMNS, add_features

FEATURE_LABELS = {
    "SeniorCitizen": "Adulto mayor",
    "tenure": "Antigüedad (meses)",
    "MonthlyCharges": "Cargo mensual",
    "TotalCharges": "Cargo total",
    "n_services": "Número de servicios",
    "monthly_per_tenure": "Cargo mensual relativo a la antigüedad",
    "is_new_customer": "Cliente nuevo (6 meses o menos)",
    "gender": "Género",
    "Partner": "Tiene pareja",
    "Dependents": "Tiene dependientes",
    "PhoneService": "Servicio telefónico",
    "MultipleLines": "Líneas múltiples",
    "InternetService": "Servicio de internet",
    "OnlineSecurity": "Seguridad en línea",
    "OnlineBackup": "Respaldo en línea",
    "DeviceProtection": "Protección de dispositivo",
    "TechSupport": "Soporte técnico",
    "StreamingTV": "Streaming de TV",
    "StreamingMovies": "Streaming de películas",
    "Contract": "Contrato",
    "PaperlessBilling": "Factura electrónica",
    "PaymentMethod": "Método de pago",
}


# Variables que miden lo mismo y se muestran como un solo factor: {clave: (etiqueta, variables)}.
FACTOR_GROUPS: dict[str, tuple[str, tuple[str, ...]]] = {
    "tenure_group": (
        "Antigüedad y facturación acumulada",
        ("tenure", "is_new_customer", "monthly_per_tenure", "TotalCharges"),
    ),
    "services_group": (
        "Servicios contratados y cargo mensual",
        ("InternetService", *SERVICE_COLUMNS, "n_services", "MonthlyCharges"),
    ),
}


class UnsupportedModelError(TypeError):
    """El modelo guardado no es una regresión logística: no hay explicación exacta."""


@dataclass(frozen=True)
class Factor:
    feature: str  # nombre original de la variable, p. ej. "Contract"
    label: str  # nombre legible, p. ej. "Contrato"
    value: str  # valor del cliente, p. ej. "Month-to-month"
    contribution: float  # contribución al log-odds (positiva = aumenta el riesgo)
    components: tuple[Factor, ...] = ()  # variables que suma, si es un grupo de FACTOR_GROUPS

    @property
    def effect(self) -> str:
        return "aumenta" if self.contribution > 0 else "reduce"


@dataclass(frozen=True)
class Explanation:
    intercept: float
    factors: list[Factor]  # ordenados por |contribución| descendente

    @property
    def logit(self) -> float:
        return self.intercept + sum(f.contribution for f in self.factors)

    @property
    def probability(self) -> float:
        return 1.0 / (1.0 + math.exp(-self.logit))


@dataclass
class ExplanationCase:
    """Todo lo que un generador de texto necesita para redactar la explicación."""

    probability: float
    threshold: float
    predicted_churn: bool
    model_name: str
    factors_up: list[Factor]
    factors_down: list[Factor]
    context: list[str] = field(default_factory=list)  # fragmentos recuperados (RAG)


def format_value(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return str(value)


def _source_variables(columns: ColumnTransformer) -> list[str]:
    """Variable original de cada columna que produce el preprocesamiento (one-hot repite nombre)."""
    names: list[str] = []
    for name, transformer, cols in columns.transformers_:
        if name == "num":
            names.extend(cols)
        elif name == "cat":
            for col, categories in zip(cols, transformer.categories_):
                names.extend([col] * len(categories))
    return names


def contribution_matrix(pipeline: Pipeline, customers: pd.DataFrame) -> pd.DataFrame:
    """Contribución exacta al log-odds: una fila por cliente, una columna por variable original.

    Transforma a todos los clientes en una sola llamada: O(n·d) operaciones en NumPy, sin
    repetir por fila el costo fijo de pandas y scikit-learn.
    """
    model = pipeline.named_steps["model"]
    if not isinstance(model, LogisticRegression):
        raise UnsupportedModelError(
            f"La explicación exacta solo existe para regresión logística; el modelo es {type(model).__name__}."
        )
    preprocess = pipeline.named_steps["preprocess"]
    per_column = preprocess.transform(customers) * model.coef_[0]  # (n, d) * (d,)
    codes, variables = pd.factorize(np.array(_source_variables(preprocess.named_steps["columns"]), dtype=object))
    membership = np.eye(len(variables))[codes]  # (d, v): qué columna pertenece a qué variable
    return pd.DataFrame(per_column @ membership, index=customers.index, columns=variables)


def explain_customer(pipeline: Pipeline, customer: pd.DataFrame) -> Explanation:
    """Contribuciones exactas por variable para UN cliente (DataFrame de una fila, datos crudos)."""
    contributions = contribution_matrix(pipeline, customer).iloc[0]
    raw = add_features(customer).iloc[0]
    factors = [
        Factor(name, FEATURE_LABELS.get(name, name), format_value(raw[name]), float(value))
        for name, value in contributions.items()
    ]
    factors.sort(key=lambda f: abs(f.contribution), reverse=True)
    return Explanation(intercept=float(pipeline.named_steps["model"].intercept_[0]), factors=factors)


def group_value(group: str, values: dict[str, str]) -> str:
    """Resumen legible de un grupo a partir de los valores ya formateados de sus variables."""
    if group == "tenure_group":
        return f"{values['tenure']} {'mes' if values['tenure'] == '1' else 'meses'}"
    internet = "Sin internet" if values["InternetService"] == "No" else values["InternetService"]
    noun = "servicio" if values["n_services"] == "1" else "servicios"
    return f"{internet}, {values['n_services']} {noun}, cargo mensual {values['MonthlyCharges']}"


def group_factors(factors: list[Factor]) -> list[Factor]:
    """Suma las variables de cada grupo de FACTOR_GROUPS y reordena por |contribución|.

    La contribución total no cambia: solo se presenta junto lo que el modelo no puede separar.
    """
    by_feature = {f.feature: f for f in factors}
    grouped = []
    for key, (label, features) in FACTOR_GROUPS.items():
        parts = tuple(by_feature.pop(name) for name in features if name in by_feature)
        if parts:
            values = {f.feature: f.value for f in parts}
            total = sum(f.contribution for f in parts)
            parts = tuple(sorted(parts, key=lambda f: abs(f.contribution), reverse=True))
            grouped.append(Factor(key, label, group_value(key, values), total, parts))
    grouped.extend(by_feature.values())
    return sorted(grouped, key=lambda f: abs(f.contribution), reverse=True)


def top_factors(explanation: Explanation, k: int = 3) -> tuple[list[Factor], list[Factor]]:
    """(k factores que más aumentan el riesgo, k que más lo reducen), con las redundantes agrupadas."""
    factors = group_factors(explanation.factors)
    up = [f for f in factors if f.contribution > 0][:k]
    down = [f for f in factors if f.contribution < 0][:k]
    return up, down


def retrieval_query(factors: list[Factor]) -> str:
    """Texto de consulta para el recuperador a partir de los factores más relevantes.

    De cada grupo usa solo su primera variable (antigüedad, tipo de internet): con todas, la
    consulta se parecía siempre al fragmento que enumera las variables correlacionadas.
    """
    parts = []
    for f in factors:
        if f.components:
            representative = FACTOR_GROUPS[f.feature][1][0]
            f = next(c for c in f.components if c.feature == representative)
        parts.append(f"{f.label} {f.feature} {f.value}")
    return " ".join(parts)
