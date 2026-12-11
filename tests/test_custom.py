from importlib.util import find_spec

import numpy as np
from optuna.distributions import CategoricalDistribution
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline

import ptf_builder as ptf


def synthetic_sets(missing=False):
    rng = np.random.default_rng(17)
    x, z = rng.normal(size=(2, 36))
    frame = pd.DataFrame({"x": x, "z": z, "y": 2*x + z + 0.1*rng.normal(size=36),
                          "site": np.repeat(np.arange(12), 3)},
                         index=np.arange(36)*2+7)
    if missing:
        frame.loc[frame.index[1::7], "x"] = np.nan
        frame.loc[frame.index[3::8], "z"] = np.nan
    return frame.iloc[:18].copy(), frame.iloc[18:].copy()


def test_custom_without_hpo():
    train, _ = synthetic_sets()
    learner = LinearRegression()
    predictors = ["x", "z"]

    folds = GroupKFold(3)
    expected = cross_val_predict(
        learner, train[predictors], train.y,
        cv=folds, groups=train.site,
    )

    result = ptf.evaluate_candidate(
        train, target="y", predictors=predictors,
        groups="site", learner=learner,
    )

    np.testing.assert_array_equal(result["oof"], expected)
    assert result["rmse"] == np.sqrt(np.mean((train.y.to_numpy() - expected)**2))
    assert result["best_params"] == {}
    assert result["trials"].empty

    study = ptf.search_ptfs(
        train, target="y", space={"all": {"XZ": ("x", "z")}},
        groups="site", learner=learner, seed=0, n_trials=1,
    )

    ptfs = ptf.finalize_ptfs(train, studies=[study], learner=learner)
    row = ptfs["portfolio"].iloc[0]

    assert row.RMSE_cv == result["rmse"]
    assert row.best_params == {}
    assert row.tuning_trials.empty
    assert not hasattr(learner, "coef_")


def test_custom_hpo():
    train, _ = synthetic_sets(missing=True)
    predictors = ["x", "z"]
    X, y = train[predictors], train.y

    learner = Pipeline([("imputer", SimpleImputer()), ("model", LinearRegression())])
    folds = GroupKFold(3)

    result = ptf.evaluate_candidate(
        train, target="y", predictors=predictors,
        groups="site", learner=learner,
        hyperparameter_space={"model__fit_intercept": CategoricalDistribution([True, False])},
        hpo_trials=3,
    )

    trials = result["trials"]
    errors, predictions = [], []

    for trial in trials.itertuples():
        model = clone(learner).set_params(model__fit_intercept=trial.params_model__fit_intercept)
        oof = cross_val_predict(model, X, y, cv=folds, groups=train.site)

        errors.append(np.sqrt(np.mean((y.to_numpy() - oof)**2)))
        predictions.append(oof)

    best = int(np.argmin(errors))

    assert len(trials) == 3
    np.testing.assert_array_equal(trials.value, errors)
    assert result["best_trial"] == best
    assert result["rmse"] == errors[best]
    assert result["best_params"] == {"model__fit_intercept": trials.iloc[best].params_model__fit_intercept}

    np.testing.assert_array_equal(result["oof"], predictions[best])
    pd.testing.assert_index_equal(result["oof"].index, train.index)
    # Predictor availability is measured before imputation.
    assert result["predictor_availability"] == 100 * 31 / 36
    assert not hasattr(learner["imputer"], "statistics_")


def test_custom_portfolio(tmp_path):
    train, test = synthetic_sets(missing=True)
    learner = Pipeline([("imputer", SimpleImputer()), ("model", LinearRegression())])

    space = {"base": {"X": ("x",)}, "more": {"OFF": (), "Z": ("z",)}}
    hyperparameters = {"model__fit_intercept": CategoricalDistribution([True, False])}

    study = ptf.search_ptfs(
        train, target="y", space=space, groups="site",
        learner=learner, hyperparameter_space=hyperparameters,
        seed=0, n_trials=6, n_startup_trials=2,
    )

    assert len(study.trials) == 6

    for trial in study.trials:
        assert trial.state.name == "COMPLETE"

        predictors = trial.user_attrs["predictors"]
        assert predictors in [["x"], ["x", "z"]]

        params = {"model__fit_intercept": trial.params["model__model__fit_intercept"]}
        model = clone(learner).set_params(**params)

        oof = cross_val_predict(
            model, train[predictors], train.y,
            cv=GroupKFold(3), groups=train.site,
        )

        rmse = np.sqrt(np.mean((train.y.to_numpy() - oof)**2))
        availability = 100 * train[predictors].notna().to_numpy().mean()

        assert trial.values == [rmse, -availability, len(predictors)]

    ptfs, candidates = ptf.finalize_ptfs(
        train, studies=[study], learner=learner,
        hpo_trials=2, return_evaluated=True,
    )

    for row in candidates.itertuples():
        assert row.tuning_trials.iloc[0].params_model__fit_intercept == row.mo_params["model__fit_intercept"]

    portfolio = ptfs["portfolio"]
    expected = {}

    # Fit reference models directly with scikit-learn.
    for row in portfolio.itertuples():
        model = clone(learner).set_params(**row.best_params)
        model.fit(train[row.predictors], train.y)
        expected[tuple(row.predictors)] = model.predict(test[row.predictors])

    evaluated = ptf.evaluate_test(ptfs, test)
    scores = evaluated["portfolio"].set_index("candidate_id")

    formats = [(".joblib", None)]
    if find_spec("skops") is not None:
        formats.append((".skops", ["numpy.dtype"]))

    for suffix, trusted in formats:
        path = tmp_path / f"ptfs{suffix}"
        ptf.save_portfolio(evaluated, path)
        ptfs = ptf.load_portfolio(path, trusted=trusted)
        pd.testing.assert_frame_equal(
            ptfs["portfolio"], ptf.portfolio(evaluated), check_exact=True
        )

        for row in evaluated["portfolio"].itertuples():
            predicted = ptf.predict(ptfs, test, candidate_id=row.candidate_id)
            np.testing.assert_array_equal(predicted, expected[tuple(row.predictors)])

            rmse = np.sqrt(np.mean((test.y.to_numpy() - expected[tuple(row.predictors)])**2))
            assert scores.loc[row.candidate_id, "RMSE_test"] == rmse

    assert not hasattr(learner["imputer"], "statistics_")
    assert not hasattr(learner["model"], "coef_")
