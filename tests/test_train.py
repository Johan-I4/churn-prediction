import json

import joblib

from src.train import main


def test_train_end_to_end_on_synthetic_data(synthetic_csv, tmp_path):
    models_dir, reports_dir = tmp_path / "models", tmp_path / "reports"
    metrics = main(
        [
            "--data", str(synthetic_csv),
            "--models-dir", str(models_dir),
            "--reports-dir", str(reports_dir),
        ]
    )
    assert (models_dir / "churn_pipeline.joblib").exists()
    for name in ["cv_results.csv", "results.md", "metrics.json", "precision_recall.png", "calibration.png"]:
        assert (reports_dir / name).exists()

    bundle = joblib.load(models_dir / "churn_pipeline.joblib")
    assert 0.05 <= bundle["threshold"] <= 0.95
    assert 0.5 < metrics["test"]["roc_auc"] <= 1.0
    saved = json.loads((reports_dir / "metrics.json").read_text(encoding="utf-8"))
    assert saved["best_model"] == bundle["model_name"]
    # El beneficio siempre se publica junto a su rival simple y su punto de equilibrio
    assert {"net_benefit_rule", "break_even_success_rate"} <= set(saved["test"])
    fixed = {row["success_rate"]: row["net_benefit_fixed"] for row in saved["sensitivity"]}
    assert fixed[0.3] == saved["test"]["net_benefit_model"]
    assert 0 < saved["calibration"]["brier"] < saved["calibration"]["brier_base_rate"]
    results = (reports_dir / "results.md").read_text(encoding="utf-8")
    assert "simulación" in results and "Regla: mes a mes con fibra óptica" in results
