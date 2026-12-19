from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
import pickle
import subprocess
import sys
from unittest.mock import Mock

import joblib
from lightgbm import LGBMRegressor
import numpy as np
import optuna
from optuna.distributions import CategoricalDistribution, FloatDistribution, IntDistribution
import pandas as pd
import pytest
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

import ptf_builder as ptf
from ptf_builder import core
from ptf_builder.core import _build_estimator, _pareto


SMALL_SPACE = {
    "n_estimators": IntDistribution(2, 5),
    "max_features": FloatDistribution(0.5, 1.0),
    "min_samples_leaf": IntDistribution(1, 3),
    "max_depth": IntDistribution(2, 5),
}


def synthetic_train_set():
    return pd.DataFrame({
        "profile_id": np.repeat(["Z", "B", "C", "A", "D", "E"], [1, 2, 2, 3, 3, 5]),
        "sand": [2, 5, np.nan, 1, 8, 9, 3, np.nan, 15, 7, 4, 11, 12, 6, np.nan, 18],
        "clay": [5, 1, 3, np.nan, 8, 9, 2, 10, 4, 12, 7, 6, 11, np.nan, 2, 6],
        "soil": ["z", "b", "b", None, "c", "a", "a", "a", "d", None, "d", "e", "e", "e", "e", "e"],
        "empty": [np.nan] * 16,
        "flag": [True, False] * 8,
        "y": [2., 5., 4., 1., 8., 11., 6., 3., 22., 9., 5., 16., 20., 13., 8., 40.],
    }, index=pd.Index([80, 11, 95, 3, 57, 108, 4, 99, 0, 27, 6, 55, 9, 15, 18, 2], name="row_id"))


def reference_inputs(training, held, estimator=ExtraTreesRegressor):
    """Prepare reference predictors for training and prediction."""
    training = training.replace([np.inf, -np.inf], np.nan)
    held = held.replace([np.inf, -np.inf], np.nan)
    categorical = training.select_dtypes(exclude=["number", "bool"]).columns

    # Native categorical predictors for LightGBM.
    if estimator is LGBMRegressor:
        for name in categorical:
            levels = sorted(training[name].dropna().unique())
            training[name] = pd.Categorical(training[name], categories=levels)
            held[name] = pd.Categorical(held[name], categories=levels)

        return training, held

    # Numeric predictors and one-hot encoding for forests.
    numeric = training.select_dtypes(include=["number", "bool"]).columns
    X_train = training[numeric].to_numpy(dtype=float)
    X_held = held[numeric].to_numpy(dtype=float)

    if len(categorical):
        train_cat = training[categorical].astype(object)
        held_cat = held[categorical].astype(object)
        train_cat = train_cat.where(train_cat.notna(), np.nan)
        held_cat = held_cat.where(held_cat.notna(), np.nan)
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        X_train = np.column_stack([X_train, encoder.fit_transform(train_cat)])
        X_held = np.column_stack([X_held, encoder.transform(held_cat)])

    return X_train, X_held


def reference_oof(frame, predictors, folds, estimator, params, model_seed):
    """Compute reference out-of-fold predictions."""
    oof = np.empty(len(frame))

    fixed = {}
    if estimator is LGBMRegressor:
        fixed = {"objective": "regression", "metric": "rmse", "verbosity": -1}

    for train_idx, val_idx in folds:
        X_train, X_val = reference_inputs(
            frame[predictors].iloc[train_idx], frame[predictors].iloc[val_idx], estimator,
        )

        model = estimator(**params, random_state=model_seed, n_jobs=1, **fixed)
        model.fit(X_train, frame.y.iloc[train_idx])
        oof[val_idx] = model.predict(X_val)

    return oof


@pytest.fixture(scope="module")
def training_inputs():
    train = synthetic_train_set().reset_index(drop=True)

    test = pd.DataFrame({
        "profile_id": ["v1", "v1", "v2", "v2", "v3", "v3", "v3", "v3"],
        "sand": [None, 4., 9., 2., 14., 7., 18., 25.],
        "clay": [4., None, 3., 7., 2., 6., None, 1.],
        "soil": ["unseen", "b", None, "a", "d", "e", "unseen", "z"],
        "empty": [np.nan] * 8,
        "flag": [False, False, False, True, True, True, True, False],
        "y": [2., 1., 9., 4., 15., 8., 21., 30.],
    }, index=[71, 8, 24, 3, 92, 15, 42, 6])

    settings = dict(
        target="y", groups="profile_id", n_trials=12,
        cv_folds=3, model_seed=29, hyperparameter_space=SMALL_SPACE,
        space={
            "psd": {"OFF": (), "SAND": ("sand",), "PSD": ("sand", "clay")},
            "pedology": {"OFF": (), "SOIL": ("soil",)},
        },
    )

    studies = [ptf.search_ptfs(train, seed=seed, **settings) for seed in (0, 1)]

    return train, test, settings, studies


@pytest.fixture(scope="module")
def finalized(training_inputs):
    train, _, _, studies = training_inputs
    return ptf.finalize_ptfs(
        train, studies=studies, hpo_trials=0,
    )


def test_invalid_predictors():
    train = synthetic_train_set()
    invalid_spaces = [
        {"x": {"OFF": ()}},
        {"x": {"on": ("sand", "sand")}},
        {"x": {"on": ("sand",)}, "z": {"on": ("sand", "clay")}},
    ]

    for space in invalid_spaces:
        with pytest.raises(ValueError):
            ptf.search_ptfs(
                train, target="y", space=space, seed=0,
                n_trials=1, hyperparameter_space={},
            )

    with pytest.raises(ValueError):
        ptf.evaluate_candidate(
            train, target="y", predictors=["sand", "y"], hyperparameter_space={},
        )


@pytest.mark.parametrize("grouped", [False, True])
def test_cross_validation(grouped):
    train = synthetic_train_set()
    predictors = ["sand", "clay"]

    if grouped:
        labels = np.repeat([0, 1, 2, 3, 4, 5], [1, 2, 2, 3, 3, 5])
        folds = list(GroupKFold(3).split(train, groups=labels))
    else:
        train = train.drop(columns="profile_id")
        folds = list(KFold(3, shuffle=True, random_state=7).split(train))

    expected = cross_val_predict(
        ExtraTreesRegressor(random_state=123, n_jobs=1),
        train[predictors].to_numpy(), train.y, cv=folds,
    )

    result = ptf.evaluate_candidate(
        train, target="y", predictors=predictors,
        groups="profile_id" if grouped else None,
        cv_folds=3, cv_seed=7, hyperparameter_space={},
    )

    expected_fold = np.empty(len(train), dtype=int)
    for number, (_, held) in enumerate(folds):
        expected_fold[held] = number

    np.testing.assert_array_equal(result["oof"], expected)
    np.testing.assert_array_equal(result["fold"], expected_fold)
    pd.testing.assert_index_equal(result["oof"].index, train.index)
    pd.testing.assert_index_equal(result["fold"].index, train.index)
    rmse = np.sqrt(np.mean((train.y.to_numpy() - expected) ** 2))
    assert result["rmse"] == rmse
    assert result["predictor_availability"] == 100 * 27 / 32
    assert result["p"] == 2
    assert result["predictors"] == predictors
    assert result["trials"].empty
    assert result["best_params"] == {}


@pytest.mark.parametrize("learner, estimator", [
    ("extra_trees", ExtraTreesRegressor),
    ("random_forest", RandomForestRegressor),
    ("lightgbm", LGBMRegressor),
])
def test_hyperparameter_tuning(learner, estimator):
    train = synthetic_train_set()
    train.loc[11, "sand"] = np.inf
    predictors = ["sand", "soil", "empty", "flag"]
    space = {"n_estimators": IntDistribution(2, 5)}
    if learner == "lightgbm":
        space["min_child_samples"] = IntDistribution(1, 2)

    groups = pd.factorize(train.profile_id, sort=False)[0]
    folds = list(GroupKFold(3).split(train, groups=groups))

    result = ptf.evaluate_candidate(
        train, target="y", predictors=predictors, learner=learner,
        groups="profile_id", model_seed=29, tuning_seed=11,
        hyperparameter_space=space, hpo_trials=3,
    )

    trials = result["trials"]
    parameters = []
    predictions = []
    errors = []
    for trial in trials.to_dict("records"):
        params = {name: trial[f"params_{name}"] for name in space}
        oof = reference_oof(train, predictors, folds, estimator, params, 29)
        parameters.append(params)
        predictions.append(oof)
        errors.append(np.sqrt(np.mean((train.y.to_numpy() - oof) ** 2)))

    best = int(np.argmin(errors))
    assert len(trials) == 3
    assert trials.state.eq("COMPLETE").all()
    np.testing.assert_array_equal(trials.value, errors)
    np.testing.assert_array_equal(result["oof"], predictions[best])
    assert result["best_trial"] == best
    assert result["best_params"] == parameters[best]
    assert result["rmse"] == errors[best]
    assert result["predictor_availability"] == 100 * 42 / 64
    assert result["p"] == 4


def test_joint_search_and_resume(tmp_path):
    train = synthetic_train_set()
    groups = pd.factorize(train.profile_id, sort=False)[0]
    folds = list(GroupKFold(3).split(train, groups=groups))

    settings = dict(
        target="y", groups="profile_id", model_seed=29, n_trials=6,
        space={
            "sand": {"OFF": (), "on": ("sand",)},
            "clay": {"OFF": (), "on": ("clay",)},
        },
        hyperparameter_space={"n_estimators": IntDistribution(2, 5)},
        seed=10, n_startup_trials=2, n_ei_candidates=7, multivariate=True, group=True,
    )

    valid_designs = [["sand"], ["clay"], ["sand", "clay"]]

    study = ptf.search_ptfs(train, **settings)

    assert len(study.trials) == 6
    for trial in study.trials:
        assert trial.state.name == "COMPLETE"
        predictors = trial.user_attrs["predictors"]
        assert predictors in valid_designs

        model = ExtraTreesRegressor(
            n_estimators=trial.params["model__n_estimators"],
            random_state=29, n_jobs=1,
        )
        oof = cross_val_predict(model, train[predictors].to_numpy(), train.y, cv=folds)
        rmse = np.sqrt(np.mean((train.y.to_numpy() - oof) ** 2))
        availability = 100 * train[predictors].notna().to_numpy().mean()

        assert trial.values == [rmse, -availability, len(predictors)]

    # Resume an interrupted search in a new Python process.
    output = tmp_path / "search"
    partial = ptf.search_ptfs(train, **settings, output=output, max_new_trials=1)
    assert len(partial.trials) == 1

    checkpoint = output / "study.joblib"
    resume_code = """
import pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[2]).parent.parent))
import ptf_builder as ptf
assert Path(ptf.__file__).resolve() == Path(sys.argv[2])
train, settings = pickle.load(sys.stdin.buffer)
ptf.search_ptfs(train, **settings, output=sys.argv[1], resume=True)
"""
    subprocess.run(
        [sys.executable, "-B", "-c", resume_code, str(output), str(Path(ptf.__file__).resolve())],
        input=pickle.dumps((train, settings)), cwd=tmp_path,
        capture_output=True, check=True,
    )

    resumed = joblib.load(checkpoint)
    assert len(resumed.trials) == 6
    for actual, expected in zip(resumed.trials, study.trials, strict=True):
        assert actual.number == expected.number
        assert actual.state == expected.state
        assert actual.params == expected.params
        assert actual.distributions == expected.distributions
        assert actual.values == expected.values
        assert actual.user_attrs["predictors"] == expected.user_attrs["predictors"]

    before = checkpoint.read_bytes()
    same = ptf.search_ptfs(train, **settings, output=output, resume=True)
    assert len(same.trials) == len(study.trials)
    assert checkpoint.read_bytes() == before


def test_pareto_front():
    table = pd.DataFrame({
        "candidate_id": list("abcdef"),
        "RMSE_cv": [1., 1., 2., 2., 1., 0.5],
        "A_train": [80., 80., 80., 100., 80., 60.],
        "p": [1, 1, 1, 2, 2, 3],
    })

    assert set(_pareto(table, "RMSE_cv").candidate_id) == {"a", "b", "d", "f"}


def test_pooling(training_inputs):
    train, test, settings, studies = training_inputs

    pooled = optuna.create_study(directions=["minimize"] * 3)
    for study in studies:
        pooled.add_trials(study.trials)

    expected = {
        tuple(sorted(trial.user_attrs["predictors"])) for trial in pooled.best_trials
    }

    ptfs = ptf.finalize_ptfs(train, studies=studies[::-1], hpo_trials=0)

    portfolio = ptfs["portfolio"]
    models = ptfs["models"]
    assert {tuple(sorted(p)) for p in portfolio.predictors} == expected
    assert len(portfolio) == len(expected)
    assert set(models) == {tuple(p) for p in portfolio.predictors}
    assert "candidate_id" not in portfolio

    for row in portfolio.itertuples():
        trials = [
            (study, trial)
            for study in studies
            for trial in study.trials
            if sorted(trial.user_attrs["predictors"]) == sorted(row.predictors)
        ]

        study, best = min(
            trials,
            key=lambda pair: (
                pair[1].values[0], pair[1].number, pair[0].user_attrs["inputs"]["seed"],
            ),
        )

        params = {
            name.removeprefix("model__"): value
            for name, value in best.params.items()
            if name.startswith("model__")
        }

        assert row.study_name == study.study_name
        assert row.search_seed == study.user_attrs["inputs"]["seed"]
        assert row.mo_trial == best.number
        assert row.RMSE_mo == row.RMSE_cv == best.values[0]
        assert row.best_params == row.mo_params == params
        assert row.tuning_trials.empty

        X_train, X_test = reference_inputs(train[row.predictors], test[row.predictors])
        model = ExtraTreesRegressor(**params, random_state=settings["model_seed"], n_jobs=1)
        model.fit(X_train, train.y)
        np.testing.assert_array_equal(
            models[tuple(row.predictors)].predict(test[row.predictors]),
            model.predict(X_test),
        )


def test_incompatible_studies(training_inputs):
    train, _, _, studies = training_inputs

    incompatible = deepcopy(studies[1])
    incompatible.set_user_attr(
        "inputs", {**incompatible.user_attrs["inputs"], "model_seed": 901},
    )

    incomplete = optuna.create_study(directions=studies[0].directions)
    incomplete.set_user_attr("inputs", studies[0].user_attrs["inputs"])
    incomplete.add_trials(studies[0].trials[:-1])

    invalid_studies = [
        [studies[0], incompatible],
        [incomplete],
    ]

    for sources in invalid_studies:
        with pytest.raises(ValueError):
            ptf.finalize_ptfs(train, studies=sources, hpo_trials=0)


def test_empty_hyperparameter_space():
    train = synthetic_train_set()

    study = ptf.search_ptfs(
        train, target="y", groups="profile_id", seed=0, n_trials=1,
        space={"x": {"on": ("sand",)}}, hyperparameter_space={},
    )

    ptfs = ptf.finalize_ptfs(train, studies=[study], hpo_trials=5)

    row = ptfs["portfolio"].iloc[0]
    assert row.RMSE_cv == study.trials[0].values[0]
    assert row.best_params == {}
    assert row.tuning_trials.empty
    assert ptfs["tuning"] is None


@pytest.mark.parametrize("grouped", [False, True])
def test_incumbent(grouped):
    train = synthetic_train_set().reset_index(drop=True)
    groups = "profile_id" if grouped else None
    labels = pd.factorize(train.profile_id, sort=False)[0] if grouped else None

    study = ptf.search_ptfs(
        train, target="y", space={"x": {"on": ("sand",)}},
        groups=groups, seed=0, n_trials=2,
        cv_folds=3, cv_seed=7, hyperparameter_space=SMALL_SPACE,
    )

    best = min(study.trials, key=lambda trial: trial.values[0])
    incumbent = {
        name.removeprefix("model__"): value
        for name, value in best.params.items()
        if name.startswith("model__")
    }

    # The first tuning trial reuses the incumbent.
    ptfs = ptf.finalize_ptfs(train, studies=[study], hpo_trials=1)

    row = ptfs["portfolio"].iloc[0]
    trials = row.tuning_trials
    assert len(trials) == 1
    assert {name: trials.iloc[0][f"params_{name}"] for name in SMALL_SPACE} == incumbent
    assert trials.value.tolist() == [best.values[0]]
    assert row.RMSE_cv == best.values[0]
    assert row.best_params == row.mo_params == incumbent

    if not grouped:
        test = pd.DataFrame({"sand": [2., 8.], "y": [3., 7.]})
        scores = ptf.evaluate_test(ptfs, test)["portfolio"]
        assert scores.n_rows.tolist() == [2]
        assert np.isfinite(scores.RMSE_test).all()

    # Set the old RMSE to zero to check that it is not reused.
    altered = optuna.create_study(directions=study.directions)
    altered.set_user_attr("inputs", study.user_attrs["inputs"])
    for trial in study.trials:
        altered.add_trial(optuna.trial.create_trial(
            values=[0., *trial.values[1:]], params=trial.params,
            distributions=trial.distributions, user_attrs=trial.user_attrs,
        ))

    ptfs = ptf.finalize_ptfs(train, studies=[altered], hpo_trials=2, cv_folds=5)

    row = ptfs["portfolio"].iloc[0]
    splitter = GroupKFold(5) if grouped else KFold(5, shuffle=True, random_state=7)
    folds = list(splitter.split(train, groups=labels))

    parameters = []
    errors = []
    for trial in row.tuning_trials.to_dict("records"):
        params = {name: trial[f"params_{name}"] for name in SMALL_SPACE}
        oof = cross_val_predict(
            ExtraTreesRegressor(**params, random_state=123, n_jobs=1),
            train[["sand"]].to_numpy(), train.y, cv=folds,
        )

        parameters.append(params)
        errors.append(np.sqrt(np.mean((train.y.to_numpy() - oof) ** 2)))

    best = int(np.argmin(errors))
    assert len(errors) == 2
    assert row.tuning_trials.state.eq("COMPLETE").all()
    np.testing.assert_array_equal(row.tuning_trials.value, errors)
    assert parameters[0] == row.mo_params
    assert row.best_params == parameters[best]
    assert row.tuning_best_trial == best
    assert row.RMSE_mo == 0.
    assert row.RMSE_cv == errors[best]
    assert row.RMSE_cv > 0.


@pytest.mark.parametrize("degradation", [0., 1.])
def test_finalization(monkeypatch, degradation):
    train = synthetic_train_set().reset_index(drop=True)
    train[["sand", "clay"]] = train[["sand", "clay"]].fillna(0.)

    template = ptf.search_ptfs(
        train, target="y", groups="profile_id", seed=0, n_trials=3,
        hyperparameter_space={"n_estimators": CategoricalDistribution([2, 3])},
        max_new_trials=0,
        space={"x": {"x": ("sand",), "xy": ("sand", "clay"), "y": ("clay",)}},
    )

    study = optuna.create_study(directions=template.directions)
    study.set_user_attr("inputs", template.user_attrs["inputs"])
    for option, predictors, rmse in [
        ("xy", ["sand", "clay"], 1.),
        ("y", ["clay"], 3.),
        ("x", ["sand"], 2.),
    ]:
        study.add_trial(optuna.trial.create_trial(
            values=[rmse, -100., len(predictors)],
            params={"design__x": option, "model__n_estimators": 2},
            distributions={
                "design__x": CategoricalDistribution(["x", "xy", "y"]),
                "model__n_estimators": CategoricalDistribution([2, 3]),
            },
            user_attrs={"predictors": predictors},
        ))

    tuned = []

    def evaluate(data, **kwargs):
        predictors = kwargs["predictors"]
        tuned.append(predictors)
        assert kwargs["initial_params"] == {"n_estimators": 2}
        score = 0.5 if predictors == ["sand"] else 1. + degradation
        return {
            "rmse": score, "best_params": {"n_estimators": 3}, "best_trial": 1,
            "trials": pd.DataFrame({"value": [score + 1., score]}),
        }

    monkeypatch.setattr(core, "evaluate_candidate", evaluate)
    ptfs, evaluated = ptf.finalize_ptfs(train, studies=[study], hpo_trials=2, return_evaluated=True)

    portfolio = ptfs["portfolio"]
    models = ptfs["models"]
    assert sorted(tuned) == [["sand"], ["sand", "clay"]]
    assert portfolio.predictors.tolist() == [["sand"]]

    row = portfolio.iloc[0]
    assert row.RMSE_cv == 0.5
    assert row.best_params == {"n_estimators": 3}

    key = tuple(row.predictors)
    assert set(models) == {key}
    assert models[key].get_params()["model__n_estimators"] == 3

    assert "candidate_id" not in portfolio
    assert "candidate_id" not in evaluated
    assert "in_final_portfolio" not in portfolio

    assert len(evaluated) == 2
    assert evaluated.loc[evaluated.in_final_portfolio, "predictors"].tolist() == [["sand"]]

    excluded = evaluated.loc[~evaluated.in_final_portfolio].iloc[0]
    assert excluded.predictors == ["sand", "clay"]
    assert excluded.best_params == {"n_estimators": 2}
    assert excluded.RMSE_cv == 1.

    default_ptfs = ptf.finalize_ptfs(train, studies=[study], hpo_trials=2)
    pd.testing.assert_frame_equal(default_ptfs["portfolio"], portfolio, check_exact=True)
    assert set(default_ptfs["models"]) == set(models)

    X = train[row.predictors]
    np.testing.assert_array_equal(
        default_ptfs["models"][key].predict(X),
        models[key].predict(X),
    )


@pytest.mark.parametrize("n_ptfs,width", [(1, 2), (99, 2), (100, 3)])
def test_candidate_numbering(n_ptfs, width):
    names = [f"x{i}" for i in range(n_ptfs)]
    table = pd.DataFrame({
        "target": "y", "learner": "custom",
        "predictors": [[name] for name in names],
        "p": 1, "A_train": 100., "RMSE_cv": 1.,
    })
    models = {(name,): Mock(predict=Mock(return_value=np.zeros(2))) for name in names}
    ptfs = {
        "portfolio": table, "models": models,
        "inputs": {"target": "y", "groups": None}, "train_groups": None,
    }
    test = pd.DataFrame({name: [0., 1.] for name in names}).assign(y=[0., 2.])

    evaluated = ptf.evaluate_test(ptfs, test)
    assert evaluated["portfolio"].candidate_id.tolist() == [
        f"PTF{i:0{width}d}" for i in range(1, n_ptfs + 1)
    ]


def test_candidate_associations():
    table = pd.DataFrame({
        "target": "y", "learner": "custom",
        "predictors": [["b", "c"], ["z", "a"], ["e"], ["d"], ["c"], ["b"], ["h", "f"]],
        "p": [2, 2, 1, 1, 1, 1, 2], "A_train": [100., 100., 90., 90., 80., 100., 100.],
        "RMSE_cv": np.arange(7, dtype=float),
    }, index=[21, 4, 91, 16, 5, 51, 10])
    test = pd.DataFrame({name: [0., 1., 2.] for name in "abcdefhz"}, index=[71, 8, 24])
    test["y"] = [0., 2., 1.]

    # The first five models have distinct predictions and the same RMSE.
    errors = [
        [1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1], [-1, -1, -1],
        [0.8734] * 3, [0.8733] * 3,
    ]

    models = {}
    for names, error in zip(table.predictors, errors):
        model = Mock()
        model.predict.return_value = test.y.to_numpy() + error
        models[tuple(names)] = model

    ptfs = {
        "portfolio": table, "models": models,
        "inputs": {"target": "y", "groups": None}, "train_groups": None,
    }
    evaluated, predictions = ptf.evaluate_test(ptfs, test, return_predictions=True)

    # Rank by unrounded RMSE, then p, decreasing availability and sorted names.
    expected = {
        ("h", "f"): "PTF01",
        ("b",): "PTF02",
        ("d",): "PTF03",
        ("e",): "PTF04",
        ("c",): "PTF05",
        ("z", "a"): "PTF06",
        ("b", "c"): "PTF07",
    }
    portfolio = evaluated["portfolio"]
    assert portfolio.predictors.map(tuple).tolist() == list(expected)
    assert portfolio.candidate_id.tolist() == list(expected.values())

    for key, candidate_id in expected.items():
        assert evaluated["models"][candidate_id] is models[key]
        pd.testing.assert_frame_equal(models[key].predict.call_args.args[0], test[list(key)])
        part = predictions.loc[predictions.candidate_id == candidate_id]
        np.testing.assert_array_equal(part.predicted, models[key].predict.return_value)

    ids = [expected[tuple(names)] for names in table.predictors]
    np.testing.assert_array_equal(predictions.candidate_id, np.repeat(ids, len(test)))


def test_evaluation_and_export(training_inputs, finalized, tmp_path, monkeypatch):
    _, test_set, _, _ = training_inputs
    portfolio = finalized["portfolio"].copy(deep=True)
    models = finalized["models"]

    monkeypatch.setattr(
        Pipeline, "fit",
        Mock(side_effect=AssertionError("No fit on test set")),
    )

    evaluated, predictions = ptf.evaluate_test(finalized, test_set, return_predictions=True)
    without_predictions = ptf.evaluate_test(finalized, test_set)
    pd.testing.assert_frame_equal(
        without_predictions["portfolio"], evaluated["portfolio"], check_exact=True
    )

    scores = evaluated["portfolio"].set_index("candidate_id")
    observed = test_set.y.to_numpy()
    assert len(predictions) == len(portfolio) * len(test_set)

    ids = {}

    for row in evaluated["portfolio"].itertuples():
        key = tuple(row.predictors)
        ids[key] = row.candidate_id

        assert evaluated["models"][row.candidate_id] is models[key]
        assert without_predictions["models"][row.candidate_id] is models[key]
        expected = models[key].predict(test_set[row.predictors])
        part = predictions.loc[predictions.candidate_id == row.candidate_id]
        np.testing.assert_array_equal(part.predicted, expected)
        np.testing.assert_array_equal(part.observed, observed)
        assert part.group_id.tolist() == test_set.profile_id.tolist()
        assert part.row_index.tolist() == list(range(len(test_set)))

        residual = expected - observed
        score = scores.loc[row.candidate_id]
        assert score.RMSE_test == np.sqrt(np.mean(residual**2))
        assert score.Bias_test == residual.mean()
        assert score.R2_test == 1 - np.sum(residual**2) / np.sum((observed - observed.mean())**2)
        assert score.n_rows == len(test_set)
        assert score.n_independent_units == test_set.profile_id.nunique()

    # Restore the original portfolio order after ranking by test RMSE.
    order = [ids[tuple(names)] for names in portfolio.predictors]
    construction = scores.loc[order, portfolio.columns].reset_index(drop=True)

    pd.testing.assert_frame_equal(construction, portfolio, check_exact=True)
    np.testing.assert_array_equal(predictions.candidate_id, np.repeat(order, len(test_set)))
    pd.testing.assert_frame_equal(finalized["portfolio"], portfolio, check_exact=True)

    columns = [
        "candidate_id", "target", "learner", "predictors",
        "p", "A_train", "RMSE_test",
    ]

    formats = [(".joblib", None)]
    if find_spec("skops") is not None:
        from skops.io.exceptions import UntrustedTypesFoundException

        formats.append((".skops", [
            "ptf_builder.core._finite",
            "ptf_builder.core._categorical_na",
            "sklearn.compose._column_transformer.make_column_selector",
            "sklearn.tree._tree.Tree",
        ]))

    for suffix, trusted in formats:
        path = tmp_path / f"ptfs{suffix}"
        ptf.save_portfolio(evaluated, path)
        if suffix == ".skops":
            with pytest.raises(UntrustedTypesFoundException):
                ptf.load_portfolio(path)
        ptfs = ptf.load_portfolio(path, trusted=trusted)

        assert set(ptfs) == {"portfolio", "models"}
        pd.testing.assert_frame_equal(
            ptfs["portfolio"], evaluated["portfolio"][columns], check_exact=True
        )
        pd.testing.assert_frame_equal(
            ptf.portfolio(ptfs), evaluated["portfolio"][columns], check_exact=True
        )

        for row in evaluated["portfolio"].itertuples():
            expected = predictions.loc[
                predictions.candidate_id == row.candidate_id, "predicted"
            ]

            predicted = ptf.predict(ptfs, test_set, candidate_id=row.candidate_id)
            np.testing.assert_array_equal(predicted, expected)
            pd.testing.assert_index_equal(predicted.index, test_set.index)

        with pytest.raises(ValueError, match="The portfolio has already been evaluated"):
            ptf.evaluate_test(ptfs, test_set)

    with pytest.raises(ValueError, match="The portfolio has already been evaluated"):
        ptf.evaluate_test(evaluated, test_set)

    with pytest.raises(ValueError, match="Expected a .joblib or .skops file"):
        ptf.save_portfolio(evaluated, tmp_path / "ptfs.tmp")
    with pytest.raises(ValueError, match="Expected a .joblib or .skops file"):
        ptf.load_portfolio(tmp_path / "ptfs.tmp")
    with pytest.raises(ValueError, match="trusted is only supported for Skops files"):
        ptf.load_portfolio(tmp_path / "ptfs.joblib", trusted=[])


def test_invalid_test_evaluation(training_inputs, finalized, monkeypatch):
    train_set, test_set, _, _ = training_inputs

    overlap = test_set.assign(profile_id=train_set.profile_id.iloc[0])
    with pytest.raises(ValueError):
        ptf.evaluate_test(finalized, overlap)

    # Every PTF must predict all test observations.
    model = next(iter(finalized["models"].values()))
    incomplete = np.array([1., 2., np.nan, 4., 5., 6., 7., 8.])
    monkeypatch.setattr(model, "predict", lambda X: incomplete)
    with pytest.raises(ValueError):
        ptf.evaluate_test(finalized, test_set)


def test_calibration():
    table = pd.DataFrame({
        "candidate_id": ["PTF02", "PTF01", "PTF03"],
        "target": "y", "learner": "extra_trees",
        "predictors": [["sand"], ["sand", "soil"], ["clay"]],
        "p": [1, 2, 1],
        "A_train": [92., 95., 90.],
        "RMSE_test": [1., .5, 1.5],
    })

    models = {
        name: Mock(predict=Mock(return_value=np.zeros(3)))
        for name in table.candidate_id
    }

    ptfs = {"portfolio": table, "models": models}

    X = pd.DataFrame({
        "sand": [1., np.inf, 3.],
        "clay": [np.nan, 5., 6.],
    }, index=[9, 2, 2])

    y = pd.Series([1., 2., 4.], index=X.index)

    with pytest.warns(UserWarning):
        diagnostics = ptf.portfolio(ptfs, X, y).set_index("candidate_id")

    assert diagnostics.calibration_RMSE.eq(np.sqrt(7.)).all()
    assert diagnostics.calibration_N.eq(3).all()
    assert diagnostics.application_input_availability.to_dict() == pytest.approx({
        "PTF01": 100 * 2 / 6, "PTF02": 100 * 2 / 3, "PTF03": 100 * 2 / 3,
    })
    assert diagnostics.loc["PTF01", "application_missing_predictors"] == ["soil"]

    X = X.assign(soil=None)
    diagnostics = ptf.portfolio(ptfs, X).set_index("candidate_id")
    assert diagnostics.loc["PTF01", "application_missing_predictors"] == []
    assert diagnostics.loc["PTF01", "application_input_availability"] == pytest.approx(100 * 2 / 6)

    # Check tie-breaking when calibration errors are equal.
    assert ptf.recommend(ptfs, X, y)["candidate_id"] == "PTF02"
    table.loc[table.candidate_id == "PTF02", "A_train"] = 90.
    assert ptf.recommend(ptfs, X, y)["candidate_id"] == "PTF03"

    # Lower calibration error.
    models["PTF01"].predict.return_value = y.to_numpy()
    assert ptf.recommend(ptfs, X, y)["candidate_id"] == "PTF01"

    # Incomplete predictions.
    models["PTF01"].predict.return_value = [1., np.nan, 4.]
    with pytest.raises(ValueError, match="Predictions must be finite"):
        ptf.portfolio(ptfs, X, y)
    with pytest.raises(ValueError, match="Predictions must be finite"):
        ptf.recommend(ptfs, X, y)

    for model in models.values():
        model.fit.assert_not_called()


@pytest.mark.parametrize("learner", ["extra_trees", "random_forest", "lightgbm"])
def test_missing_predictors(learner, tmp_path):
    train = pd.DataFrame({
        "number": pd.Series([1., 2., pd.NA, 4., 5., 6., 7., 8.], dtype="Float64"),
        "category": ["a", "b", None, "a", "b", "a", "b", "a"],
        "constant": ["same"] * 8,
    })

    model = _build_estimator(learner, 123).set_params(model__n_estimators=3)
    if learner == "lightgbm":
        model.set_params(model__min_child_samples=1)
    model.fit(train, np.arange(8.))

    table = pd.DataFrame([{
        "candidate_id": "fixed", "target": "y", "learner": learner,
        "predictors": list(train), "p": 3, "A_train": 90., "RMSE_test": 1.,
    }])

    ptfs = {"portfolio": table, "models": {"fixed": model}}
    X = pd.DataFrame({
        "number": pd.array([2., pd.NA, 9.], dtype="Float64"),
    }, index=[9, 3, 3])

    explicit = X.assign(
        category=pd.Series(None, index=X.index, dtype=object),
        constant=pd.Series(None, index=X.index, dtype=object),
    )

    expected = pd.Series(model.predict(explicit), index=X.index, name="y")

    formats = [(".joblib", None)]
    if find_spec("skops") is not None:
        trusted = [
            "ptf_builder.core._native_categories",
            "lightgbm.sklearn.LGBMRegressor",
            "lightgbm.basic.Booster",
            "collections.OrderedDict",
        ] if learner == "lightgbm" else [
            "ptf_builder.core._finite",
            "ptf_builder.core._categorical_na",
            "sklearn.compose._column_transformer.make_column_selector",
            "sklearn.tree._tree.Tree",
        ]
        formats.append((".skops", trusted))

    for suffix, trusted in formats:
        path = tmp_path / f"ptfs{suffix}"
        ptf.save_portfolio(ptfs, path)
        loaded = ptf.load_portfolio(path, trusted=trusted)
        pd.testing.assert_frame_equal(loaded["portfolio"], table, check_exact=True)

        with pytest.warns(UserWarning):
            predicted = ptf.predict(loaded, X, candidate_id="fixed")
        pd.testing.assert_series_equal(predicted, expected, check_exact=True)

        # Check categorical predictors represented by entirely missing float columns.
        all_na = X.assign(category=np.nan, constant=np.nan)
        pd.testing.assert_series_equal(
            ptf.predict(loaded, all_na, candidate_id="fixed"), expected, check_exact=True
        )

        with pytest.warns(UserWarning):
            predicted = ptf.predict(loaded, explicit.drop(columns="number"), candidate_id="fixed")

        np.testing.assert_array_equal(predicted, model.predict(explicit.assign(number=np.nan)))

        unseen = explicit.assign(category=["unseen", None, "a"])
        assert np.isfinite(ptf.predict(loaded, unseen, candidate_id="fixed")).all()


def test_invalid_resume(training_inputs, tmp_path):
    train, _, settings, _ = training_inputs

    ptf.search_ptfs(train, **settings, seed=0, output=tmp_path, max_new_trials=1)

    checkpoint = tmp_path / "study.joblib"
    before = checkpoint.read_bytes()

    with pytest.raises(ValueError):
        ptf.search_ptfs(
            train, **{**settings, "model_seed": 30}, seed=0,
            output=tmp_path, resume=True,
        )

    with pytest.raises(FileExistsError):
        ptf.search_ptfs(train, **settings, seed=0, output=tmp_path)

    assert checkpoint.read_bytes() == before


def test_checkpoint_write_failure(training_inputs, tmp_path, monkeypatch):
    train, _, settings, _ = training_inputs

    ptf.search_ptfs(train, **settings, seed=0, output=tmp_path, max_new_trials=1)

    checkpoint = tmp_path / "study.joblib"
    before = checkpoint.read_bytes()

    # Simulate a failure after writing has started.
    def interrupt_dump(study, path):
        Path(path).write_bytes(b"incomplete serialization")
        raise OSError("Save failure")

    monkeypatch.setattr(joblib, "dump", interrupt_dump)
    with pytest.raises(OSError):
        ptf.search_ptfs(
            train, **settings, seed=0, output=tmp_path, resume=True, max_new_trials=1,
        )

    assert checkpoint.read_bytes() == before
