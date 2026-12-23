import json

import numpy as np
import pytest

from src.tune import corrected_paired_ttest, main


def test_corrected_ttest_matches_the_formula_by_hand():
    d = [0.01, 0.02, 0.03, 0.02, 0.02]  # media 0.02, varianza muestral 5e-5
    t, p = corrected_paired_ttest(d, n_train=80, n_test=20)
    assert t == pytest.approx(0.02 / np.sqrt((1 / 5 + 20 / 80) * 5e-5))
    assert 0 < p < 0.05


def test_correction_is_more_conservative_than_the_plain_ttest():
    from scipy import stats

    d = np.array([0.01, -0.005, 0.02, 0.004, 0.012])
    _, corrected = corrected_paired_ttest(d, n_train=80, n_test=20)
    assert corrected > stats.ttest_1samp(d, 0).pvalue


def test_identical_models_give_no_evidence():
    assert corrected_paired_ttest([0, 0, 0], 80, 20) == (0.0, 1.0)


def test_tune_writes_a_report_for_both_tree_models(synthetic_csv, tmp_path):
    report = main(
        ["--data", str(synthetic_csv), "--reports-dir", str(tmp_path), "--n-iter", "1", "--eval-repeats", "1"]
    )
    assert set(report["models"]) == {"Random Forest", "Gradient Boosting (HistGB)"}
    assert json.loads((tmp_path / "tuning.json").read_text(encoding="utf-8")) == report
    assert "Nadeau-Bengio" in (tmp_path / "tuning.md").read_text(encoding="utf-8")
