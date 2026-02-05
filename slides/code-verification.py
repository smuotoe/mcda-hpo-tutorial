"""Verify all code examples from the HPO tutorial slides.

Run with: uv run python slides/code-verification.py
"""

import logging
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.datasets import fetch_california_housing, make_classification
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestClassifier,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "verification_output"
OUTPUT_DIR.mkdir(exist_ok=True)

passed = 0
failed = 0


def report(name: str, success: bool, detail: str = "") -> None:
    """Report test result."""
    global passed, failed
    status = "PASS" if success else "FAIL"
    if success:
        passed += 1
    else:
        failed += 1
    msg = f"  [{status}] {name}"
    if detail:
        msg += f" -- {detail}"
    logger.info(msg)


def make_data() -> (
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
):
    """Create a small classification dataset for testing."""
    X, y = make_classification(
        n_samples=200,
        n_features=10,
        n_informative=5,
        random_state=42,
    )
    split = 160
    return X[:split], X[split:], y[:split], y[split:]


def test_grid_search_cv() -> None:
    """Test GridSearchCV from slide 02."""
    logger.info("Section 02: Grid Search")
    X_train, X_test, y_train, y_test = make_data()

    param_grid = {
        "n_estimators": [50, 100, 200],
        "max_depth": [3, 5, 10, None],
        "min_samples_split": [2, 5, 10],
    }
    expected_combos = 3 * 4 * 3
    grid_search = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
    )
    grid_search.fit(X_train, y_train)
    n_combos = len(grid_search.cv_results_["mean_test_score"])
    report(
        "GridSearchCV combinations",
        n_combos == expected_combos,
        f"{n_combos} == {expected_combos}",
    )
    report(
        "GridSearchCV best_params_",
        isinstance(grid_search.best_params_, dict),
    )
    report(
        "GridSearchCV best_score_",
        0.0 <= grid_search.best_score_ <= 1.0,
        f"{grid_search.best_score_:.4f}",
    )


def test_random_search_cv() -> None:
    """Test RandomizedSearchCV from slide 02."""
    logger.info("Section 02: Random Search")
    X_train, X_test, y_train, y_test = make_data()

    param_distributions = {
        "n_estimators": randint(50, 500),
        "max_depth": randint(2, 30),
        "min_samples_split": randint(2, 20),
        "max_features": uniform(0.1, 0.9),
    }
    random_search = RandomizedSearchCV(
        RandomForestClassifier(random_state=42),
        param_distributions,
        n_iter=20,
        cv=5,
        scoring="accuracy",
        random_state=42,
        n_jobs=-1,
    )
    random_search.fit(X_train, y_train)
    n_iters = len(random_search.cv_results_["mean_test_score"])
    report("RandomizedSearchCV n_iter", n_iters == 20)
    report(
        "RandomizedSearchCV best_score_",
        0.0 <= random_search.best_score_ <= 1.0,
        f"{random_search.best_score_:.4f}",
    )


def test_scipy_distributions() -> None:
    """Test scipy distributions from slide 02."""
    logger.info("Section 02: Distributions")
    samples_int = randint(50, 500).rvs(size=10, random_state=42)
    report("randint samples in range", all(50 <= s < 500 for s in samples_int))

    samples_uni = uniform(0.1, 0.9).rvs(size=10, random_state=42)
    report("uniform samples in range", all(0.1 <= s < 1.0 for s in samples_uni))

    samples_log = loguniform(1e-4, 1e-1).rvs(size=10, random_state=42)
    report(
        "loguniform samples in range",
        all(1e-4 <= s <= 1e-1 for s in samples_log),
    )


def test_cross_val_score() -> None:
    """Test cross_val_score from slide 03."""
    logger.info("Section 03: Cross-Validation")
    X_train, _, y_train, _ = make_data()
    model = RandomForestClassifier(random_state=42)
    scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
    report("cross_val_score returns 5 scores", len(scores) == 5)
    report(
        "cross_val_score mean",
        0.0 <= scores.mean() <= 1.0,
        f"Mean: {scores.mean():.4f} (+/- {scores.std():.4f})",
    )


def test_stratified_kfold() -> None:
    """Test StratifiedKFold from slide 03."""
    logger.info("Section 03: StratifiedKFold")
    X_train, _, y_train, _ = make_data()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    param_grid = {"n_estimators": [50, 100], "max_depth": [5, 10]}
    grid_search = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid,
        cv=skf,
    )
    grid_search.fit(X_train, y_train)
    report("StratifiedKFold + GridSearchCV", hasattr(grid_search, "best_params_"))


def test_pipeline() -> None:
    """Test Pipeline from slide 03 pitfalls."""
    logger.info("Section 03: Pipeline")
    X_train, _, y_train, _ = make_data()
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", RandomForestClassifier(random_state=42)),
    ])
    scores = cross_val_score(pipe, X_train, y_train, cv=5)
    report("Pipeline cross_val_score", len(scores) == 5)


def test_nested_cv() -> None:
    """Test nested CV from slide 03."""
    logger.info("Section 03: Nested CV")
    X_train, _, y_train, _ = make_data()
    model = RandomForestClassifier(random_state=42)
    param_grid = {
        "n_estimators": [50, 100],
        "max_depth": [5, 10],
    }
    grid_search = GridSearchCV(model, param_grid, cv=3)
    outer_scores = cross_val_score(grid_search, X_train, y_train, cv=3)
    report(
        "Nested CV outer scores",
        len(outer_scores) == 3,
        f"Nested CV: {outer_scores.mean():.4f}",
    )


def test_optuna_basic() -> None:
    """Test basic Optuna study from slide 04."""
    logger.info("Section 04: Optuna Basic Study")
    try:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        report("Optuna import", False, "optuna not installed")
        return

    X_train, _, y_train, _ = make_data()

    def objective(trial: optuna.Trial) -> float:
        n_estimators = trial.suggest_int("n_estimators", 50, 200)
        max_depth = trial.suggest_int("max_depth", 2, 15)
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
        )
        score = cross_val_score(model, X_train, y_train, cv=3, scoring="accuracy")
        return score.mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=10)

    report("Optuna study.best_params", isinstance(study.best_params, dict))
    report(
        "Optuna study.best_value",
        0.0 <= study.best_value <= 1.0,
        f"{study.best_value:.4f}",
    )
    report("Optuna study.best_trial", hasattr(study.best_trial, "number"))


def test_optuna_regression() -> None:
    """Test Optuna regression study from slide 04."""
    logger.info("Section 04: Optuna Regression")
    try:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        report("Optuna import", False, "optuna not installed")
        return

    housing = fetch_california_housing()
    X, y = housing.data[:500], housing.target[:500]

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 200),
            "learning_rate": trial.suggest_float("lr", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        }
        model = GradientBoostingRegressor(**params, random_state=42)
        scores = cross_val_score(
            model, X, y, cv=3, scoring="neg_mean_squared_error"
        )
        return scores.mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=10)

    report("Optuna regression best_value", study.best_value < 0)
    report("Optuna regression best_params", "lr" in study.best_params)


def test_optuna_suggest_types() -> None:
    """Test Optuna suggest methods from slide 04."""
    logger.info("Section 04: Optuna Suggest Types")
    try:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        report("Optuna import", False, "optuna not installed")
        return

    def objective(trial: optuna.Trial) -> float:
        trial.suggest_int("n_estimators", 50, 500)
        trial.suggest_float("lr", 1e-4, 1e-1, log=True)
        trial.suggest_categorical("kernel", ["linear", "rbf"])
        trial.suggest_int("step_param", 10, 100, step=10)
        return 0.0

    study = optuna.create_study()
    study.optimize(objective, n_trials=1)
    params = study.best_params
    report("suggest_int", isinstance(params["n_estimators"], int))
    report("suggest_float (log)", isinstance(params["lr"], float))
    report("suggest_categorical", params["kernel"] in ["linear", "rbf"])
    report("suggest_int (step)", params["step_param"] % 10 == 0)


def test_optuna_visualization_imports() -> None:
    """Test Optuna visualization imports from slide 04."""
    logger.info("Section 04: Optuna Visualization Imports")
    try:
        from optuna.visualization import (  # noqa: F401
            plot_contour,
            plot_optimization_history,
            plot_param_importances,
            plot_slice,
        )

        report("optuna.visualization imports", True)
    except ImportError as e:
        report("optuna.visualization imports", False, str(e))


def test_optuna_multi_objective() -> None:
    """Test multi-objective Optuna from slide 04."""
    logger.info("Section 04: Optuna Multi-Objective")
    try:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        report("Optuna import", False, "optuna not installed")
        return

    X_train, X_test, y_train, y_test = make_data()

    def objective(trial: optuna.Trial) -> tuple[float, float]:
        import time

        n_estimators = trial.suggest_int("n_estimators", 10, 100)
        model = RandomForestClassifier(
            n_estimators=n_estimators, random_state=42
        )
        accuracy = cross_val_score(model, X_train, y_train, cv=3).mean()
        model.fit(X_train, y_train)
        start = time.perf_counter()
        model.predict(X_test)
        pred_time = time.perf_counter() - start
        return accuracy, pred_time

    study = optuna.create_study(directions=["maximize", "minimize"])
    study.optimize(objective, n_trials=5)
    report(
        "Multi-objective best_trials",
        len(study.best_trials) > 0,
        f"{len(study.best_trials)} Pareto-optimal trials",
    )


def main() -> None:
    """Run all verification tests."""
    logger.info("=" * 60)
    logger.info("HPO Tutorial - Code Verification")
    logger.info("=" * 60)

    test_grid_search_cv()
    test_random_search_cv()
    test_scipy_distributions()
    test_cross_val_score()
    test_stratified_kfold()
    test_pipeline()
    test_nested_cv()
    test_optuna_basic()
    test_optuna_regression()
    test_optuna_suggest_types()
    test_optuna_visualization_imports()
    test_optuna_multi_objective()

    logger.info("=" * 60)
    logger.info(f"Results: {passed} passed, {failed} failed")
    logger.info("=" * 60)

    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
