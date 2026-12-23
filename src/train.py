"""Entrena, evalúa y guarda el modelo de churn.

Uso:
    python -m src.train --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv

Genera:
    models/churn_pipeline.joblib   pipeline + umbral (lo usa la API)
    reports/cv_results.csv         tabla de validación cruzada
    reports/results.md             resumen de resultados en Markdown
    reports/metrics.json           métricas en test
    reports/precision_recall.png   curva precision-recall con el umbral elegido
    reports/calibration.png        curva de calibración (predicho contra observado)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from numpy.typing import ArrayLike  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    f1_score,
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (  # noqa: E402
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline  # noqa: E402

from .data import DEFAULT_DATA_PATH, load_xy  # noqa: E402
from .evaluate import (  # noqa: E402
    break_even_success_rate,
    calibration_summary,
    classification_summary,
    net_benefit,
    pick_threshold,
    rule_baseline,
    sensitivity,
)
from .modeling import get_models  # noqa: E402

SCORING = {
    "AUC": "roc_auc",
    # zero_division=0: el baseline nunca predice churn y no debe lanzar warnings
    "Precision": make_scorer(precision_score, zero_division=0),
    "Recall": make_scorer(recall_score, zero_division=0),
    "F1": make_scorer(f1_score, zero_division=0),
    "Accuracy": "accuracy",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Opciones de línea de comandos: datos, semilla, folds y supuestos de costos."""
    p = argparse.ArgumentParser(description="Entrena el modelo de churn")
    p.add_argument("--data", default=str(DEFAULT_DATA_PATH))
    p.add_argument("--models-dir", default="models")
    p.add_argument("--reports-dir", default="reports")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--cv-folds", type=int, default=5)
    # Supuestos de costos (edítalos según tu caso de negocio)
    p.add_argument("--value-lost", type=float, default=500.0, help="valor de un cliente perdido")
    p.add_argument("--offer-cost", type=float, default=50.0, help="costo de una oferta de retención")
    p.add_argument("--success-rate", type=float, default=0.3, help="prob. de que la oferta retenga")
    return p.parse_args(argv)


def df_to_markdown(df: pd.DataFrame, index_name: str = "Modelo") -> str:
    """Tabla Markdown con el índice como primera columna."""
    cols = [index_name] + list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for name, row in df.iterrows():
        lines.append("| " + " | ".join([str(name)] + [str(v) for v in row.values]) + " |")
    return "\n".join(lines)


def run_cv(
    models: dict[str, Pipeline], X: pd.DataFrame, y: pd.Series, cv: StratifiedKFold
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Evalúa los modelos en los mismos folds. Devuelve (tabla ordenada por AUC, AUC medio)."""
    rows, means = {}, {}
    for name, pipe in models.items():
        res = cross_validate(pipe, X, y, cv=cv, scoring=SCORING, n_jobs=None)
        rows[name] = {
            m: f"{res[f'test_{m}'].mean():.4f} ± {res[f'test_{m}'].std():.4f}" for m in SCORING
        }
        means[name] = res["test_AUC"].mean()
        print(f"  {name:32s} AUC={means[name]:.4f}")
    table = pd.DataFrame(rows).T
    order = sorted(means, key=means.get, reverse=True)
    return table.loc[order], means


def plot_pr(y: ArrayLike, proba: ArrayLike, threshold: float, path: Path) -> None:
    """Curva precision-recall con el punto del umbral elegido."""
    precision, recall, _ = precision_recall_curve(y, proba)
    summary = classification_summary(y, proba, threshold)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(recall, precision, lw=2, label="Curva precision-recall (CV)")
    ax.scatter(
        [summary["recall"]],
        [summary["precision"]],
        color="crimson",
        zorder=3,
        label=f"Umbral elegido = {threshold:.2f}",
    )
    ax.axhline(float(np.mean(y)), ls="--", color="gray", label="Tasa base de churn")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall (predicciones out-of-fold en train)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_calibration(y: ArrayLike, proba: ArrayLike, threshold: float, path: Path) -> None:
    """Predicho contra observado en 10 grupos del mismo tamaño (deciles de probabilidad)."""
    observed, predicted = calibration_curve(y, proba, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot([0, 1], [0, 1], ls="--", color="gray", label="Calibración perfecta")
    ax.plot(predicted, observed, marker="o", lw=2, label=f"Modelo (CV, {len(observed)} grupos)")
    ax.axvline(threshold, ls=":", color="crimson", label=f"Umbral elegido = {threshold:.2f}")
    ax.set_xlabel("Probabilidad media predicha")
    ax.set_ylabel("Proporción real de bajas")
    ax.set_title("Calibración (predicciones out-of-fold en train)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def to_json(data: object) -> str:
    """JSON estándar: los valores no finitos (inf, nan) se guardan como null."""

    def clean(value: object) -> object:
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return None if isinstance(value, float) and not np.isfinite(value) else value

    return json.dumps(clean(data), indent=2, ensure_ascii=False, allow_nan=False)


def strategy_row(
    name: str, y: ArrayLike, proba: ArrayLike, threshold: float, cost: dict[str, float]
) -> str:
    """Fila Markdown con el resultado de contactar a quienes tienen proba >= umbral."""
    summary = classification_summary(y, proba, threshold)
    contacted = int((np.asarray(proba) >= threshold).sum())
    gain = net_benefit(y, proba, threshold, **cost)
    return f"| {name} | {contacted} | {summary['precision']:.1%} | {summary['recall']:.1%} | {gain:,.0f} |"


def main(argv: list[str] | None = None) -> dict:
    """Entrena, elige el umbral, evalúa una vez en test y guarda modelo y reportes."""
    args = parse_args(argv)
    models_dir, reports_dir = Path(args.models_dir), Path(args.reports_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    cost = dict(value_lost=args.value_lost, offer_cost=args.offer_cost, success_rate=args.success_rate)

    X, y = load_xy(args.data)
    print(f"Datos: {X.shape[0]} filas, tasa de churn global = {y.mean():.2%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.seed
    )
    cv = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed)

    # 1) Comparación de modelos con los mismos folds (solo sobre train)
    print(f"Validación cruzada estratificada de {args.cv_folds} folds:")
    models = get_models(args.seed)
    cv_table, means = run_cv(models, X_train, y_train, cv)
    cv_table.to_csv(reports_dir / "cv_results.csv", index_label="Modelo")

    candidates = {k: v for k, v in means.items() if not k.startswith("Baseline")}
    best_name = max(candidates, key=candidates.get)
    print(f"Mejor modelo por AUC en CV: {best_name}")

    # 2) Umbral con supuesto de costos, usando predicciones out-of-fold
    oof = cross_val_predict(clone(models[best_name]), X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold, _ = pick_threshold(y_train, oof, **cost)
    plot_pr(y_train, oof, threshold, reports_dir / "precision_recall.png")
    plot_calibration(y_train, oof, threshold, reports_dir / "calibration.png")
    calibration = calibration_summary(y_train, oof, threshold)
    near = calibration["near_threshold"]
    print(f"Umbral elegido: {threshold:.2f}  |  Brier: {calibration['brier']:.4f}")

    # 3) Entrenamiento final y evaluación en test (una sola vez)
    final = clone(models[best_name]).fit(X_train, y_train)
    proba_test = final.predict_proba(X_test)[:, 1]
    test = classification_summary(y_test, proba_test, threshold)
    baseline_acc = float(1 - y_test.mean()) if y_test.mean() < 0.5 else float(y_test.mean())
    test["baseline_accuracy"] = baseline_acc
    test["net_benefit_model"] = net_benefit(y_test, proba_test, threshold, **cost)
    test["net_benefit_contact_all"] = net_benefit(y_test, proba_test, 0.0, **cost)
    test["net_benefit_contact_none"] = 0.0
    rule = rule_baseline(X_test)
    test["net_benefit_rule"] = net_benefit(y_test, rule, 0.5, **cost)
    test["rule"] = classification_summary(y_test, rule, 0.5)
    test["break_even_success_rate"] = break_even_success_rate(
        y_test, proba_test, threshold, args.value_lost, args.offer_cost
    )
    sens = sensitivity(
        y_test, proba_test, threshold, value_lost=args.value_lost, offer_cost=args.offer_cost
    )
    metrics = {
        "best_model": best_name,
        "cost_assumptions": cost,
        "calibration": calibration,
        "test": test,
        "sensitivity": sens.to_dict(orient="records"),
    }
    (reports_dir / "metrics.json").write_text(
        to_json(metrics), encoding="utf-8"
    )

    cm = test["confusion_matrix"]
    md = [
        "## Resultados",
        "",
        f"Datos: {len(X)} clientes, churn global {y.mean():.1%}. "
        f"Split estratificado {round((1 - args.test_size) * 100)}/{round(args.test_size * 100)} "
        f"(semilla {args.seed}).",
        "",
        f"### Validación cruzada ({args.cv_folds} folds, solo train; media ± desviación)",
        "",
        df_to_markdown(cv_table),
        "",
        f"Modelo elegido por AUC en validación cruzada: **{best_name}**.",
        "",
        "### Umbral de decisión",
        "",
        f"Supuestos: un cliente perdido vale {args.value_lost:g}, una oferta de retención cuesta "
        f"{args.offer_cost:g} y retiene al cliente con probabilidad {args.success_rate:g}. "
        f"El umbral que maximiza el beneficio neto (sobre predicciones out-of-fold) es **{threshold:.2f}**.",
        "",
        "![Curva precision-recall](precision_recall.png)",
        "",
        "### Calibración (predicciones out-of-fold en train)",
        "",
        f"Brier = {calibration['brier']:.4f}, frente a {calibration['brier_base_rate']:.4f} de predecir "
        "siempre la tasa media (menor es mejor).",
        *(
            [
                f"Entre {near['low']:.2f} y {near['high']:.2f}, la zona del umbral, el modelo predice en "
                f"promedio {near['mean_predicted']:.1%} y se fue el {near['observed_rate']:.1%} "
                f"({near['n']} clientes)."
            ]
            if near["n"]
            else []
        ),
        "",
        "![Curva de calibración](calibration.png)",
        "",
        "### Test (usado una sola vez)",
        "",
        "| Métrica | Valor |",
        "|---|---|",
        f"| Accuracy del baseline (clase mayoritaria) | {baseline_acc:.4f} |",
        f"| AUC | {test['roc_auc']:.4f} |",
        f"| Precision (umbral {threshold:.2f}) | {test['precision']:.4f} |",
        f"| Recall (umbral {threshold:.2f}) | {test['recall']:.4f} |",
        f"| F1 (umbral {threshold:.2f}) | {test['f1']:.4f} |",
        f"| Matriz de confusión (TN/FP/FN/TP) | {cm['tn']} / {cm['fp']} / {cm['fn']} / {cm['tp']} |",
        "",
        "### Beneficio neto en test (simulación)",
        "",
        "No es dinero ganado: depende de los supuestos de arriba y el dataset no declara moneda.",
        "",
        "| Estrategia | Contactados | Precision | Recall | Beneficio simulado |",
        "|---|---|---|---|---|",
        strategy_row(f"Modelo (umbral {threshold:.2f})", y_test, proba_test, threshold, cost),
        strategy_row("Regla: mes a mes con fibra óptica", y_test, rule, 0.5, cost),
        strategy_row("Contactar a todos", y_test, proba_test, 0.0, cost),
        "| No contactar a nadie | 0 | – | – | 0 |",
        "",
        "### Sensibilidad a la tasa de éxito de la oferta (test)",
        "",
        f"La campaña pierde si la oferta retiene a menos del {test['break_even_success_rate']:.1%} de "
        f"quienes se iban a ir (umbral {threshold:.2f}). Esa tasa no se midió: es un supuesto.",
        "",
        f"| Tasa de éxito | Beneficio con umbral {threshold:.2f} | Umbral recalculado C/(s·V) "
        "| Beneficio con umbral recalculado |",
        "|---|---|---|---|",
        *(
            f"| {r.success_rate:.2f} | {r.net_benefit_fixed:,.0f} | {r.threshold_recomputed:.2f} "
            f"| {r.net_benefit_recomputed:,.0f} |"
            for r in sens.itertuples()
        ),
        "",
    ]
    (reports_dir / "results.md").write_text("\n".join(md), encoding="utf-8")

    # 4) Guardar el pipeline completo + umbral
    bundle = {
        "pipeline": final,
        "threshold": threshold,
        "model_name": best_name,
        "sklearn_version": sklearn.__version__,
    }
    joblib.dump(bundle, models_dir / "churn_pipeline.joblib")

    print(f"\nTest: AUC={test['roc_auc']:.4f}  precision={test['precision']:.3f}  recall={test['recall']:.3f}")
    print(f"Modelo guardado en {models_dir / 'churn_pipeline.joblib'}")
    print(f"Resumen de resultados en {reports_dir / 'results.md'}")
    return metrics


if __name__ == "__main__":
    main()
