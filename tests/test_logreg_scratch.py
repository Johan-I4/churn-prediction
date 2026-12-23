"""La versión NumPy debe dar las mismas probabilidades que scikit-learn, no solo el mismo orden."""
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.logreg_scratch import LogisticRegressionScratch, equivalent_l2
from src.modeling import build_preprocessor


@pytest.fixture(scope="module")
def design(xy):
    X, y = xy
    return build_preprocessor().fit_transform(X), y.to_numpy()


def test_equivalent_l2_is_one_over_c_times_n():
    assert equivalent_l2(C=1.0, n_samples=200) == pytest.approx(0.005)
    assert equivalent_l2(C=0.5, n_samples=200) == pytest.approx(0.01)


# Con más penalización el problema converge más rápido, así que se le exige más precisión.
@pytest.mark.parametrize("C, tolerance", [(1.0, 0.01), (0.01, 1e-4)])
def test_probabilities_match_sklearn_with_equivalent_penalty(design, C, tolerance):
    Z, y = design
    scratch = LogisticRegressionScratch(lr=0.1, n_iter=5000, l2=equivalent_l2(C, len(Z))).fit(Z, y)
    sk = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit(Z, y)
    gap = np.abs(scratch.predict_proba(Z) - sk.predict_proba(Z)[:, 1])
    assert gap.max() < tolerance


def test_loss_history_is_the_penalized_objective(design):
    """Con L2, lo que el descenso de gradiente minimiza incluye la penalización."""
    Z, y = design
    model = LogisticRegressionScratch(lr=0.1, n_iter=300, l2=0.5).fit(Z, y)
    p = model.predict_proba(Z)
    objective = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)) + 0.25 * np.sum(model.w_**2)
    assert model.loss_history_[-1] == pytest.approx(objective, abs=1e-4)
    assert np.all(np.diff(model.loss_history_) <= 1e-12)
