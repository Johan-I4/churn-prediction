"""Ajuste acotado de los modelos de árboles y comparación pareada contra la logística.

Uso (tarda varios minutos; no hace falta para entrenar ni para la API):
    python -m src.tune --n-iter 20

Responde a una pregunta: ¿la regresión logística gana solo porque los árboles se compararon
sin ajustar? Usa únicamente el 80 % de entrenamiento; el test no se toca.

1. `RandomizedSearchCV` busca hiperparámetros para Random Forest y HistGradientBoosting.
2. Los tres modelos se evalúan en folds NUEVOS (otra semilla), los mismos para todos.
   Son folds nuevos de los MISMOS clientes con los que se buscó, así que el AUC ajustado es algo
   optimista a favor de los árboles. No cambia la conclusión: ni así superan a la logística.
3. La diferencia de AUC por fold se contrasta con la corrección de Nadeau y Bengio (2003).

Genera reports/tuning.json y reports/tuning.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats
from sklearn.model_selection import (
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)

from .data import DEFAULT_DATA_PATH, load_xy
from .modeling import get_models

REFERENCE = "Regresión logística"

# Espacios pequeños a propósito: los parámetros que más controlan el sobreajuste.
SEARCH_SPACES: dict[str, dict[str, object]] = {
    "Random Forest": {
        "model__max_depth": [4, 6, 8, 12, None],
        "model__min_samples_leaf": [2, 5, 10, 20, 40],
        "model__max_features": ["sqrt", 0.3, 0.5],
    },
    "Gradient Boosting (HistGB)": {
        "model__learning_rate": stats.loguniform(0.01, 0.2),
        "model__max_iter": [50, 100, 200, 300],
        "model__max_leaf_nodes": [4, 8, 15, 31],
        "model__min_samples_leaf": [10, 20, 50, 100],
        "model__l2_regularization": stats.loguniform(1e-3, 10),
    },
}


def corrected_paired_ttest(differences: ArrayLike, n_train: int, n_test: int) -> tuple[float, float]:
    """Prueba t pareada con la corrección de Nadeau y Bengio. Devuelve (t, valor p bilateral).

    Los folds comparten datos de entrenamiento, así que sus resultados no son independientes y
    la t normal exagera la evidencia. La corrección cambia 1/J por 1/J + n_test/n_train.
    """
    d = np.asarray(differences, dtype=float)
    folds = len(d)
    variance = d.var(ddof=1)
    if variance == 0:
        return (0.0, 1.0) if d.mean() == 0 else (float(np.copysign(np.inf, d.mean())), 0.0)
    t = d.mean() / np.sqrt((1 / folds + n_test / n_train) * variance)
    return float(t), float(2 * stats.t.sf(abs(t), df=folds - 1))


def _plain(params: dict[str, object]) -> dict[str, object]:
    """Quita el prefijo del Pipeline y convierte escalares de NumPy para poder guardar JSON."""
    return {
        k.removeprefix("model__"): (v.item() if isinstance(v, np.generic) else v) for k, v in params.items()
    }


def to_markdown(report: dict) -> str:
    """Resumen legible de reports/tuning.json."""
    lines = [
        "## Ajuste de los modelos de árboles",
        "",
        f"Búsqueda aleatoria de {report['n_iter']} combinaciones por modelo, solo con train. Después, los "
        f"modelos se comparan en {report['eval_folds']} folds nuevos, iguales para todos.",
        "",
        "| Modelo | AUC sin ajustar | AUC ajustado | Diferencia contra la logística | p (Nadeau-Bengio) |",
        "|---|---|---|---|---|",
        f"| {REFERENCE} | {report['reference_auc']:.4f} | – | – | – |",
    ]
    for name, r in report["models"].items():
        lines.append(
            f"| {name} | {r['auc_default']:.4f} | {r['auc_tuned']:.4f} | "
            f"{r['mean_difference']:+.4f} | {r['p_value']:.2f} |"
        )
    lines += ["", "Hiperparámetros elegidos:", ""]
    for name, r in report["models"].items():
        chosen = ", ".join(
            f"`{k}={v:.4g}`" if isinstance(v, float) else f"`{k}={v}`" for k, v in r["best_params"].items()
        )
        lines.append(f"- **{name}:** {chosen}")
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ajusta Random Forest y HistGB y los compara con la logística")
    p.add_argument("--data", default=str(DEFAULT_DATA_PATH))
    p.add_argument("--reports-dir", default="reports")
    p.add_argument("--n-iter", type=int, default=20, help="combinaciones por modelo")
    p.add_argument("--eval-repeats", type=int, default=2, help="repeticiones de 5 folds para comparar")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-size", type=float, default=0.2)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    X, y = load_xy(args.data)
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.seed
    )
    search_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    eval_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=args.eval_repeats, random_state=args.seed + 1)
    n_test = len(X_train) // 5
    n_train = len(X_train) - n_test

    models = get_models(args.seed)
    reference = cross_val_score(models[REFERENCE], X_train, y_train, cv=eval_cv, scoring="roc_auc")
    print(f"{REFERENCE}: AUC={reference.mean():.4f}")

    results = {}
    for name, space in SEARCH_SPACES.items():
        search = RandomizedSearchCV(
            models[name], space, n_iter=args.n_iter, scoring="roc_auc", cv=search_cv,
            random_state=args.seed, refit=False,
        ).fit(X_train, y_train)
        default = cross_val_score(models[name], X_train, y_train, cv=eval_cv, scoring="roc_auc")
        tuned_model = models[name].set_params(**search.best_params_)
        tuned = cross_val_score(tuned_model, X_train, y_train, cv=eval_cv, scoring="roc_auc")
        t, p_value = corrected_paired_ttest(tuned - reference, n_train, n_test)
        results[name] = {
            "best_params": _plain(search.best_params_),
            "auc_default": float(default.mean()),
            "auc_tuned": float(tuned.mean()),
            "mean_difference": float((tuned - reference).mean()),
            "t_corrected": t,
            "p_value": p_value,
        }
        print(f"{name}: AUC {default.mean():.4f} -> {tuned.mean():.4f}  (p={p_value:.2f})", flush=True)

    report = {
        "n_iter": args.n_iter,
        "eval_folds": len(reference),
        "reference_auc": float(reference.mean()),
        "models": results,
    }
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "tuning.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (reports_dir / "tuning.md").write_text(to_markdown(report), encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
