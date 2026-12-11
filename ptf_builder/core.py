import json
import os
from numbers import Integral
from pathlib import Path
import warnings

import joblib
import numpy as np
import optuna
from optuna.distributions import (
    CategoricalDistribution, FloatDistribution, IntDistribution,
    distribution_to_json, json_to_distribution,
)
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import root_mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder


def _finite(values):
    """Convert numeric predictors to float64 and replace infinities with NaN."""
    return values.astype(np.float64).replace([np.inf, -np.inf], np.nan)


def _categorical_na(values):
    """Normalize missing values while preserving categorical inputs."""
    return values.astype(object).where(values.notna(), np.nan)


def _native_categories(frame):
    """Prepare numeric and categorical predictors for LightGBM."""
    data = frame.copy()

    for column in data.select_dtypes(include=["object", "string"]):
        data[column] = data[column].astype("category")

    for column in data.select_dtypes(include=["number"]):
        data.loc[~np.isfinite(data[column]), column] = np.nan

    return data


def _build_estimator(learner, model_seed):
    """Build a pipeline for a built-in learner or clone a custom estimator."""
    if not isinstance(learner, str):
        return clone(learner)

    if learner == "lightgbm":
        from lightgbm import LGBMRegressor

        preprocessor = FunctionTransformer(
            _native_categories, feature_names_out="one-to-one"
        )

        model = LGBMRegressor(
            objective="regression",
            metric="rmse",
            random_state=model_seed,
            n_jobs=1,
            verbosity=-1,
        )

    elif learner in ("extra_trees", "random_forest"):
        # Encode categorical predictors and allow unseen categories.
        categorical = Pipeline([
            ("missing", FunctionTransformer(_categorical_na)),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])

        # Apply preprocessing separately to numeric and categorical predictors.
        preprocessor = ColumnTransformer([
            ("num", FunctionTransformer(_finite),
             make_column_selector(dtype_include=["number", "bool"])),
            ("cat", categorical, make_column_selector(dtype_exclude=["number", "bool"])),
        ])

        estimator = RandomForestRegressor if learner == "random_forest" else ExtraTreesRegressor
        model = estimator(random_state=model_seed, n_jobs=1)

    else:
        raise ValueError(f"Unknown learner: {learner}")

    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def _validate_space(space):
    """Validate the predictor space and return its unique predictors."""
    predictors = []

    for group, options in space.items():
        if not options:
            raise ValueError(f"{group}: expected at least one option")

        signatures = []
        for columns in options.values():
            if isinstance(columns, str) or len(columns) != len(set(columns)):
                raise ValueError(f"{group}: options require sequences of unique predictors")
            signatures.append(frozenset(columns))

        if len(signatures) != len(set(signatures)):
            raise ValueError(f"{group}: duplicate options")

        columns = set().union(*signatures)
        if set(predictors) & columns:
            raise ValueError("Predictors shared across groups")

        group_predictors = dict.fromkeys(column for option in options.values() for column in option)
        predictors.extend(group_predictors)

    if not predictors:
        raise ValueError("Space must allow a nonempty predictor design")

    return predictors


def _cv_data(train_set, target, predictors, groups, cv_folds, cv_seed):
    """Prepare predictors, targets and cross-validation folds."""
    if not train_set.columns.is_unique:
        raise ValueError("Expected unique columns")
    if target in predictors or groups == target:
        raise ValueError("Target cannot be a predictor or grouping column")

    X = train_set[predictors]
    y = train_set[target]

    if not np.isfinite(y.to_numpy(dtype=float)).all():
        raise ValueError("Target values must be finite")

    if groups is None:
        if not isinstance(cv_seed, Integral):
            raise ValueError("KFold requires an integer cv_seed")
        cv = KFold(n_splits=cv_folds, shuffle=True, random_state=cv_seed)
        folds = list(cv.split(X))
    else:
        units = train_set[groups]
        if units.isna().any():
            raise ValueError("Group identifiers cannot be missing")

        # Make fold assignment independent of group names.
        labels, _ = pd.factorize(units, sort=False)
        cv = GroupKFold(n_splits=cv_folds)
        folds = list(cv.split(X, groups=labels))

    return X, y, folds


def _default_hyperparameter_space(learner):
    """Return the default hyperparameter space for a built-in learner."""
    if learner in ("extra_trees", "random_forest"):
        return {
            "n_estimators": IntDistribution(300, 800),
            "max_features": FloatDistribution(0.3, 0.7 if learner == "random_forest" else 0.8),
            "min_samples_leaf": IntDistribution(2 if learner == "random_forest" else 1, 15),
            "max_depth": IntDistribution(6, 30),
        }
    if learner == "lightgbm":
        return {
            "n_estimators": IntDistribution(300, 800),
            "learning_rate": FloatDistribution(0.01, 0.1, log=True),
            "num_leaves": IntDistribution(16, 128),
            "max_depth": IntDistribution(3, 12),
            "min_child_samples": IntDistribution(5, 50),
            "colsample_bytree": FloatDistribution(0.6, 1.0),
            "reg_lambda": FloatDistribution(0.01, 10.0, log=True),
            "reg_alpha": FloatDistribution(0.001, 1.0, log=True),
        }
    raise ValueError(f"Unknown learner: {learner}")


def _suggest_params(trial, hyperparameter_space, *, prefix=""):
    """Suggest hyperparameter values for a trial.""" 
    params = {}
    for name, distribution in (hyperparameter_space or {}).items():
        # Distinguish model hyperparameters from predictor choices in joint search.
        key = prefix + name
        if isinstance(distribution, FloatDistribution):
            value = trial.suggest_float(key, distribution.low, distribution.high,
                                       step=distribution.step, log=distribution.log)
        elif isinstance(distribution, IntDistribution):
            value = trial.suggest_int(key, distribution.low, distribution.high,
                                     step=distribution.step, log=distribution.log)
        elif isinstance(distribution, CategoricalDistribution):
            value = trial.suggest_categorical(key, distribution.choices)
        else:
            raise TypeError("Use FloatDistribution, IntDistribution or CategoricalDistribution")
        params[name] = value
    return params


def _score_cv(estimator, X, y, folds, params):
    """Compute pooled RMSE and out-of-fold predictions."""
    model = clone(estimator).set_params(**params)
    oof = np.asarray(cross_val_predict(model, X, y, cv=folds, n_jobs=1), dtype=float)
    rmse = root_mean_squared_error(y.to_numpy(dtype=float), oof)
    return rmse, oof.ravel()


def evaluate_candidate(
    train_set, *, target, predictors, hpo_trials=None, learner="extra_trees",
    groups=None, cv_folds=3, cv_seed=0, tuning_seed=0, model_seed=123,
    hyperparameter_space=None, n_startup_trials=20, n_ei_candidates=64,
    multivariate=True, group=True, initial_params=None,
):
    """
    Evaluate a fixed predictor configuration by cross-validation, with optional hyperparameter tuning.

    Parameters
    ----------
    train_set : pd.DataFrame
    target : str
    predictors : sequence of str
        Predictor column names.
    hpo_trials : int or None
        Number of tuning trials. A positive integer is required when the
        hyperparameter space is nonempty. Ignored otherwise.
    learner : str or sklearn-compatible estimator
        Preset name or unfitted estimator.
    groups : str or None
        Observation-group column for GroupKFold; None uses shuffled KFold.
    cv_folds : int
        Number of cross-validation folds.
    cv_seed : int
        Random seed for shuffled KFold.
    tuning_seed : int or None
        Random seed for hyperparameter tuning.
    model_seed : int
        Random seed for preset learners; custom learners retain their own settings.
    hyperparameter_space : dict of Optuna distributions or None
        None uses preset defaults or disables tuning for custom learners.
        An empty dictionary disables tuning.
    n_startup_trials : int
        Initial random trials, capped at hpo_trials.
    n_ei_candidates : int
        Number of candidates considered by TPE when proposing a trial.
    multivariate : bool
        Enable multivariate TPE.
    group : bool
        Enable grouped search-space decomposition in TPE. Requires multivariate=True.
    initial_params : dict or None
        Hyperparameter combination evaluated in the first tuning trial.

    Returns
    -------
    dict
        Predictor configuration, availability, CV RMSE, out-of-fold predictions,
        fold assignments, selected hyperparameters and tuning results.
    """
    preset = isinstance(learner, str)
    if preset and hyperparameter_space is None:
        hyperparameter_space = _default_hyperparameter_space(learner)
    tune = bool(hyperparameter_space)
    if tune and (not isinstance(hpo_trials, Integral) or hpo_trials < 1):
        raise ValueError("hpo_trials must be a positive integer")
    if preset and not isinstance(model_seed, Integral):
        raise ValueError("model_seed must be an integer")

    if isinstance(predictors, str):
        raise ValueError("Predictors must be a sequence of column names")

    predictors = list(predictors)
    if not predictors or len(predictors) != len(set(predictors)):
        raise ValueError("Expected nonempty, unique predictors")

    X, y, folds = _cv_data(train_set, target, predictors, groups, cv_folds, cv_seed)

    fold_number = np.empty(len(X), dtype=int)
    for number, (_, held_out) in enumerate(folds):
        fold_number[held_out] = number

    # Compute predictor availability before preprocessing.
    predictor_availability = float(100.0 * X.replace([np.inf, -np.inf], np.nan).notna().to_numpy().mean())
    estimator = _build_estimator(learner, model_seed)
    best_rmse, best_oof = np.inf, None

    def objective(trial):
        nonlocal best_rmse, best_oof
        params = _suggest_params(trial, hyperparameter_space) 
        model_params = {f"model__{name}": value for name, value in params.items()} if preset else params
        rmse, oof = _score_cv(estimator, X, y, folds, model_params)
        if best_oof is None or rmse < best_rmse:
            best_rmse, best_oof = rmse, oof
        return rmse

    best_params, trials = {}, pd.DataFrame(columns=["number", "value", "state"])
    if tune:
        sampler = optuna.samplers.TPESampler(
            seed=tuning_seed,
            n_startup_trials=min(n_startup_trials, hpo_trials),
            n_ei_candidates=n_ei_candidates,
            multivariate=multivariate,
            group=group,
        )

        study = optuna.create_study(
            direction="minimize",
            sampler=sampler,
            pruner=optuna.pruners.NopPruner(),
        )

        # Evaluate the initial hyperparameters in the first tuning trial.
        if initial_params is not None:
            study.enqueue_trial(initial_params)

        study.optimize(objective, n_trials=hpo_trials, n_jobs=1)

        best = study.best_trial
        best_params = best.params
        trials = study.trials_dataframe(attrs=("number", "value", "params", "state"))
    else:
        best_rmse, best_oof = _score_cv(estimator, X, y, folds, {})

    return {
        "predictors": predictors,
        "p": len(predictors),
        "predictor_availability": predictor_availability,
        "rmse": best_rmse,
        "oof": pd.Series(best_oof, index=X.index, name="prediction"),
        "fold": pd.Series(fold_number, index=X.index, name="fold"),
        "best_params": best_params,
        "best_trial": best.number if tune else None,
        "trials": trials,
    }


def search_ptfs(
    train_set, *, target, space, seed, n_trials, learner="extra_trees",
    groups=None, cv_folds=3, cv_seed=0, model_seed=123,
    output=None, resume=False, max_new_trials=None, hyperparameter_space=None,
    n_startup_trials=10, n_ei_candidates=24, multivariate=False, group=False,
):
    """
    Search for predictor configurations and hyperparameters using multi-objective TPE.

    Parameters
    ----------
    train_set : pd.DataFrame
        Training DataFrame with finite observed targets.
    target : str
        Target column name.
    space : dict of dict
        Ordered predictor groups and named options.
    seed : int
        Search seed.
    n_trials : int
        Total number of completed trials, including previous trials when resuming a search.
    learner : str or sklearn-compatible estimator
    	Built-in learner name or sklearn-compatible estimator.
    groups : str or None
        Observation-group column for GroupKFold; None uses shuffled KFold.
    cv_folds : int
    cv_seed : int
        KFold shuffle seed, unused for grouped CV.
    model_seed : int
    	Random seed for built-in learners.
    output : path-like or None
        Checkpoint directory; None keeps the study in memory.
    resume : bool
        Resume the saved Study and sampler in output.
    max_new_trials : int or None
        Additional trials allowed in this call; None runs the remaining budget.
    hyperparameter_space : dict of Optuna distributions or None
        None uses built-in defaults or disables tuning for custom learners.
        An empty dictionary disables hyperparameter tuning.
    n_startup_trials : int
        Initial random trials within the total budget.
    n_ei_candidates : int
        Number of candidates considered by TPE for each proposal.
    multivariate : bool
    group : bool
        Enable grouped multivariate TPE.

    Returns
    -------
    optuna.study.Study
        Search results with three objectives: pooled OOF RMSE,
        negative predictor availability and predictor count.
    """
    columns = _validate_space(space)
    preset = isinstance(learner, str)
    if preset and hyperparameter_space is None:
        hyperparameter_space = _default_hyperparameter_space(learner)
    if not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not isinstance(n_trials, Integral) or n_trials < 1:
        raise ValueError("n_trials must be a positive integer")
    if preset and (not isinstance(model_seed, Integral) or model_seed < 0):
        raise ValueError("model_seed must be a nonnegative integer")

    if max_new_trials is not None and (
        not isinstance(max_new_trials, Integral) or max_new_trials < 0
    ):
        raise ValueError("max_new_trials must be a nonnegative integer or None")

    if resume and output is None:
        raise ValueError("Resume requires an output directory")

    if output is not None:
        output = Path(output)
        checkpoint = output / "study.joblib"
        if not resume and output.exists() and any(output.iterdir()):
            raise FileExistsError("Search output is not empty; use resume=True or a new directory")

    X, y, folds = _cv_data(train_set, target, columns, groups, cv_folds, cv_seed)
    estimator = _build_estimator(learner, model_seed)

    settings = dict(
        target=target,
        # Preserve the order of groups and options when comparing searches.
        space=[
            (group, [(name, tuple(cols)) for name, cols in options.items()])
            for group, options in space.items()
        ],
        search="joint_tpe",
        learner=learner if preset else f"{type(learner).__module__}.{type(learner).__qualname__}",
        groups=groups,
        seed=seed,
        n_trials=n_trials,
        n_startup_trials=n_startup_trials,
        n_ei_candidates=n_ei_candidates,
        multivariate=multivariate,
        group=group,
        cv_folds=cv_folds,
        cv_seed=cv_seed,
        model_seed=model_seed,
        hyperparameter_space=(
            None if hyperparameter_space is None else
            [(name, distribution_to_json(dist)) for name, dist in hyperparameter_space.items()]
        ),
    )
    settings = json.loads(json.dumps(settings, default=lambda value: value.item()))

    if resume:
        study = joblib.load(checkpoint)  # Load only trusted local studies.
        if study.user_attrs.get("inputs") != settings:
            raise ValueError("Search settings differ from the saved search")
    else:
        if output is not None:
            output.mkdir(parents=True, exist_ok=True)
        study = optuna.create_study(
            directions=["minimize"] * 3,
            pruner=optuna.pruners.NopPruner(),
            sampler=optuna.samplers.TPESampler(
                seed=seed, n_startup_trials=n_startup_trials,
                n_ei_candidates=n_ei_candidates, multivariate=multivariate, group=group,
            ),
        )
        study.set_user_attr("inputs", settings)

    completed = len(study.get_trials(deepcopy=False))
    remaining = n_trials - completed
    requested = remaining if max_new_trials is None else min(remaining, max_new_trials)

    def save_study(current, trial):
        if trial is not None and trial.state.name != "COMPLETE":
            raise RuntimeError("Only completed trials can be saved")
        temporary = checkpoint.with_suffix(".tmp")
        joblib.dump(current, temporary)
        os.replace(temporary, checkpoint)

    if output is not None and not resume:
        save_study(study, None)

    # Count observed values once for each predictor.
    available_cells = X.replace([np.inf, -np.inf], np.nan).notna().sum()

    # Ensure that each PTF has at least one predictor.
    last_group = next(group for group in reversed(space) if any(space[group].values()))

    def objective(trial):
        predictors = []
        for group, options in space.items():
            if group == last_group and not predictors and not all(options.values()):
                option = trial.suggest_categorical(
                    f"design_required__{group}", [name for name, columns in options.items() if columns]
                )
            else:
                option = trial.suggest_categorical(f"design__{group}", list(options))
            predictors.extend(options[option])

        params = _suggest_params(trial, hyperparameter_space, prefix="model__")
        model_params = {f"model__{name}": value for name, value in params.items()} if preset else params

        X_candidate = X[predictors]
        rmse, _ = _score_cv(estimator, X_candidate, y, folds, model_params)
        predictor_availability = float(100 * (available_cells[predictors].sum() / X_candidate.size))

        trial.set_user_attr("predictors", predictors)

        return rmse, -predictor_availability, len(predictors)

    if requested:
        study.optimize(
            objective,
            n_trials=requested,
            n_jobs=1,
            callbacks=[save_study] if output is not None else None,
        )

    trials = study.get_trials(deepcopy=False)
    if len(trials) != completed + requested or any(trial.state.name != "COMPLETE" for trial in trials):
        raise RuntimeError("Search did not complete the requested number of trials")

    return study


def _best_trials(trials):
    """Keep the trial with the lowest RMSE for each predictor set."""
    best = {}
    for study, trial in trials:
        if not np.isfinite(trial.values).all():
            raise ValueError("Trial objectives must be finite")
        predictors = trial.user_attrs["predictors"]
        key = tuple(sorted(predictors))
        if key in best:
            previous = best[key][1]
            if (trial.values[0], trial.number) >= (previous.values[0], previous.number):
                continue
        best[key] = study, trial
    return list(best.values())


def _pareto(table, rmse):
    """Return the non-dominated PTF configurations."""
    # Express all objectives as minimization objectives.
    objectives = table[[rmse, "A_train", "p"]].to_numpy() * [1, -1, 1]

    keep = []

    for point in objectives:
        no_worse = (objectives <= point).all(axis=1)
        strictly_better = (objectives < point).any(axis=1)
        dominated = (no_worse & strictly_better).any()

        keep.append(not dominated)

    return table.loc[keep]


def finalize_ptfs(
    train_set, *, studies, hpo_trials=None, tuning_seed=0, learner=None,
    n_startup_trials=20, n_ei_candidates=64, multivariate=True, group=True,
    cv_folds=None, return_evaluated=False, n_jobs=1,
):
    """
    Build and fit a Pareto portfolio from one or more searches,
    with optional hyperparameter retuning.

    Parameters
    ----------
    train_set : pd.DataFrame
        Same training DataFrame as used in the search.
    studies : iterable of optuna.study.Study
        Complete searches with identical settings except for the search seed.
    hpo_trials : int or None
        Number of tuning trials per initial Pareto configuration.
        Zero skips retuning. Ignored if the hyperparameter space is empty.
    tuning_seed : int or None
    learner : str, sklearn-compatible estimator or None
        Inferred from the studies for built-in learners.
        For custom learners, supply the original estimator or pipeline.
    n_startup_trials : int
        Number of initial random trials, capped at hpo_trials.
    n_ei_candidates : int
        Number of candidates considered by TPE at each sampling step.
    multivariate : bool
    group : bool
        Optuna space decomposition, requiring multivariate; not CV groups.
    cv_folds : int or None
        Number of folds for retuning. None reuses the search fold count.
    return_evaluated : bool
        Also return the table of all initial Pareto configurations.
    n_jobs : int
        Number of parallel workers for hyperparameter tuning.

    Returns
    -------
    dict or tuple[dict, pd.DataFrame]
        Fitted PTF portfolio. If return_evaluated=True, also return
        the table of all initial Pareto configurations.
        Candidate IDs are provisional until test evaluation.
    """
    studies = sorted(studies, key=lambda study: study.user_attrs["inputs"]["seed"])
    settings = {key: value for key, value in studies[0].user_attrs["inputs"].items() if key != "seed"}
    if settings["search"] != "joint_tpe":
        raise ValueError("Studies must come from search_ptfs")

    all_trials = []
    for study in studies:
        inputs = study.user_attrs["inputs"]
        if {key: value for key, value in inputs.items() if key != "seed"} != settings:
            raise ValueError("Studies must have compatible search settings")

        trials = study.get_trials(deepcopy=False)
        if len(trials) != settings["n_trials"] or any(t.state.name != "COMPLETE" for t in trials):
            raise ValueError("Each study must contain the requested number of completed trials")
        all_trials.extend((study, trial) for trial in trials)

    custom = settings["learner"] not in ("extra_trees", "random_forest", "lightgbm")

    if not custom:
        if learner is not None and learner != settings["learner"]:
            raise ValueError("Learner must match the search preset")
        learner = settings["learner"]
    elif learner is None or isinstance(learner, str):
        raise ValueError("Custom searches require a learner template")

    target = settings["target"]
    groups = settings["groups"]
    candidates = []
    for study, trial in _best_trials(all_trials):
        predictors = list(trial.user_attrs["predictors"])
        params = {
            name.removeprefix("model__"): value
            for name, value in trial.params.items() if name.startswith("model__")
        }
        candidates.append({
            "predictors": predictors,
            "target": target,
            "learner": settings["learner"],
            "mo_params": params,
            "best_params": params.copy(),
            "mo_trial": trial.number,
            "study_name": study.study_name,
            "search_seed": study.user_attrs["inputs"]["seed"],
            "RMSE_mo": trial.values[0],
            "A_train": -trial.values[1],
            "p": len(predictors),
        })

    evaluated = _pareto(pd.DataFrame(candidates), "RMSE_mo")
    evaluated["RMSE_cv"] = evaluated.RMSE_mo
    evaluated["tuning_trials"] = [pd.DataFrame() for _ in range(len(evaluated))]
    evaluated["tuning_best_trial"] = None

    hyperparameter_space = {
        name: json_to_distribution(distribution)
        for name, distribution in (settings["hyperparameter_space"] or [])
    }
    if hyperparameter_space and (
        not isinstance(hpo_trials, Integral) or hpo_trials < 0
    ):
        raise ValueError("hpo_trials must be a nonnegative integer for a nonempty space")

    tune = bool(hyperparameter_space) and hpo_trials > 0
    folds = settings["cv_folds"] if cv_folds is None else cv_folds
    tuning = None
    if tune:
        results = joblib.Parallel(
            n_jobs=n_jobs,
            return_as="generator",
        )(
            joblib.delayed(evaluate_candidate)(
                train_set, target=target, predictors=row.predictors,
                learner=learner, groups=groups, cv_folds=folds,
                cv_seed=settings["cv_seed"], model_seed=settings["model_seed"],
                hyperparameter_space=hyperparameter_space,
                hpo_trials=hpo_trials, tuning_seed=tuning_seed,
                initial_params=row.mo_params, n_startup_trials=n_startup_trials,
                n_ei_candidates=n_ei_candidates, multivariate=multivariate, group=group,
            )
            for row in evaluated.itertuples()
        )

        for (index, row), result in zip(evaluated.iterrows(), results):
            evaluated.at[index, "tuning_trials"] = result["trials"]
            evaluated.at[index, "tuning_best_trial"] = result["best_trial"]
            if folds != settings["cv_folds"] or result["rmse"] < row.RMSE_mo:
                evaluated.at[index, "RMSE_cv"] = result["rmse"]
                evaluated.at[index, "best_params"] = result["best_params"]

        tuning = dict(
            hpo_trials=hpo_trials, tuning_seed=tuning_seed, cv_folds=folds,
            n_startup_trials=n_startup_trials,
            effective_n_startup_trials=min(n_startup_trials, hpo_trials),
            n_ei_candidates=n_ei_candidates, multivariate=multivariate, group=group,
        )

    # Number final portfolio members first, by increasing CV RMSE.
    evaluated["in_final_portfolio"] = evaluated.index.isin(_pareto(evaluated, "RMSE_cv").index)
    ranked = evaluated.sort_values(
        ["in_final_portfolio", "RMSE_cv", "p", "A_train", "predictors"],
        ascending=[False, True, True, False, True], kind="stable",
        key=lambda values: values.map(lambda names: tuple(sorted(names)))
        if values.name == "predictors" else values,
    )
    width = max(2, len(str(len(evaluated))))
    ranked.insert(0, "candidate_id", [f"PTF{number:0{width}d}" for number in range(1, len(ranked) + 1)])
    # Assign IDs without changing the original row order.
    evaluated.insert(0, "candidate_id", ranked.candidate_id)
    table = ranked.loc[ranked.in_final_portfolio].drop(columns="in_final_portfolio").reset_index(drop=True)

    models = {}
    for row in table.itertuples():
        params = row.best_params if custom else {
            f"model__{name}": value for name, value in row.best_params.items()
        }
        model = _build_estimator(learner, settings["model_seed"])
        model.set_params(**params)
        model.fit(train_set[row.predictors], train_set[target])
        models[row.candidate_id] = model

    ptfs = {
        "portfolio": table,
        "models": models,
        "inputs": settings,
        "studies": [(study.study_name, study.user_attrs["inputs"]["seed"]) for study in studies],
        "tuning": tuning,
        "train_groups": None if groups is None else set(train_set[groups]),
    }
    if return_evaluated:
        return ptfs, evaluated
    return ptfs


def evaluate_test(ptfs, test_set, *, return_predictions=False):
    """
    Evaluate all fitted PTFs on the same independent test set,
    without refitting or changing portfolio membership.

    PTF IDs are assigned by increasing test RMSE.

    Parameters
    ----------
    ptfs : dict
        Unevaluated portfolio returned by finalize_ptfs.
    test_set : pd.DataFrame
        Test observations with observed target values.
    return_predictions : bool
        Also return individual predictions.

    Returns
    -------
    dict or tuple[dict, pd.DataFrame]
        Evaluated portfolio. If return_predictions=True,
        also return a DataFrame of test predictions.
    """
    if "RMSE_test" in ptfs["portfolio"]:
        raise ValueError("The portfolio has already been evaluated")

    table = ptfs["portfolio"].copy()
    target = ptfs["inputs"]["target"]
    groups = ptfs["inputs"]["groups"]

    if not test_set.columns.is_unique:
        raise ValueError("Expected unique columns")

    if groups is not None:
        units = test_set[groups]
        if units.isna().any():
            raise ValueError("Test group IDs must not be missing")

        if set(units) & ptfs["train_groups"]:
            raise ValueError("Train and test sets share group IDs")

    observed = test_set[target].to_numpy(dtype=float)
    n_rows = len(test_set)
    n_units = n_rows if groups is None else units.nunique()

    metrics = []
    predictions = []

    if return_predictions:
        identity = {"row_index": np.arange(n_rows)}

        if groups is not None:
            identity["group_id"] = units.reset_index(drop=True)

    for row in table.itertuples():
        predicted = predict(
            ptfs, test_set[row.predictors], candidate_id=row.candidate_id
        ).to_numpy(dtype=float)

        metrics.append({
            "RMSE_test": root_mean_squared_error(observed, predicted),
            "Bias_test": np.mean(predicted - observed),
            "R2_test": r2_score(observed, predicted),
            "n_rows": n_rows,
            "n_independent_units": n_units,
        })

        if return_predictions:
            predictions.append(pd.DataFrame({
                "candidate_id": row.candidate_id,
                **identity,
                "observed": observed,
                "predicted": predicted,
            }))

    metrics = pd.DataFrame(metrics, index=table.index)
    table[metrics.columns] = metrics

    # Number PTFs by increasing test RMSE.
    table = table.sort_values(
        ["RMSE_test", "p", "A_train", "predictors"],
        ascending=[True, True, False, True], kind="stable", ignore_index=True,
        key=lambda values: values.map(lambda names: tuple(sorted(names)))
        if values.name == "predictors" else values,
    )
    candidate_ids = dict(zip(table.candidate_id, sorted(table.candidate_id)))
    # Apply the new IDs to the table, models and predictions.
    table["candidate_id"] = table.candidate_id.map(candidate_ids)
    models = {new: ptfs["models"][old] for old, new in candidate_ids.items()}

    for frame in predictions:
        frame["candidate_id"] = frame.candidate_id.map(candidate_ids)

    result = {**ptfs, "portfolio": table, "models": models}

    if return_predictions:
        return result, pd.concat(predictions, ignore_index=True)

    return result


def save_portfolio(ptfs, path):
    """
    Save the evaluated portfolio table and fitted models to a file.

    Parameters
    ----------
    ptfs : dict
        Evaluated portfolio.
    path : str or Path
        Destination .joblib or .skops file.

    Returns
    -------
    None
    """
    columns = [
        "candidate_id", "target", "learner", "predictors",
        "p", "A_train", "RMSE_test",
    ]
    table = ptfs["portfolio"][columns]
    if not np.isfinite(table.RMSE_test).all():
        raise ValueError("Expected finite test RMSE")

    suffix = Path(path).suffix

    if suffix == ".joblib":
        joblib.dump({"portfolio": table, "models": ptfs["models"]}, path, compress=3)
    elif suffix == ".skops":
        import skops.io as sio
        from zipfile import ZIP_DEFLATED

        sio.dump(
            {"portfolio": table.to_dict("records"), "models": ptfs["models"]},
            path, compression=ZIP_DEFLATED, compresslevel=3,
        )
    else:
        raise ValueError("Expected a .joblib or .skops file")


def load_portfolio(path, *, trusted=None):
    """
    Load a saved PTF portfolio.

    Only load trusted files.

    Parameters
    ----------
    path : str or Path
        Saved .joblib or .skops portfolio file.
    trusted : list of str or None
        Additional types or functions explicitly trusted when loading a Skops file.
        Not supported for Joblib files.

    Returns
    -------
    dict
        Portfolio table and fitted models.
    """
    suffix = Path(path).suffix

    if suffix == ".joblib":
        if trusted is not None:
            raise ValueError("trusted is only supported for Skops files")
        return joblib.load(path)

    elif suffix == ".skops":
        import skops.io as sio

        ptfs = sio.load(path, trusted=trusted)
        ptfs["portfolio"] = pd.DataFrame(ptfs["portfolio"])
        return ptfs

    else:
        raise ValueError("Expected a .joblib or .skops file")


def predict(ptfs, X_new, *, candidate_id):
    """
    Predict a soil property with a chosen PTF.

    Missing predictor columns are filled with NA and extra columns are ignored.

    Parameters
    ----------
    ptfs : dict
        Portfolio and its fitted models.
    X_new : pd.DataFrame
        Predictor values for new observations.
    candidate_id : str
        Identifier of the selected PTF.

    Returns
    -------
    pd.Series
        Predictions with the original index and target name.
    """
    table = ptfs["portfolio"].set_index("candidate_id")

    predictors = table.at[candidate_id, "predictors"]

    missing = [name for name in predictors if name not in X_new]
    inputs = X_new.reindex(columns=predictors)
    model = ptfs["models"][candidate_id]

    if missing:
        warnings.warn(
            f"Missing predictor columns filled with NA: {missing}",
            UserWarning, stacklevel=2,
        )

    if table.at[candidate_id, "learner"] == "lightgbm":
        # Restore the categorical type of entirely missing predictors.
        categorical = model.named_steps["model"].booster_.params.get("categorical_column", [])
        for position in categorical:
            name = predictors[position]
            if inputs[name].isna().all():
                inputs[name] = inputs[name].astype("category")

    predictions = np.asarray(model.predict(inputs), dtype=float)
    if predictions.shape not in ((len(X_new),), (len(X_new), 1)):
        raise ValueError("Expected one prediction per row")
    if not np.isfinite(predictions).all():
        raise ValueError("Predictions must be finite")

    return pd.Series(
        predictions.ravel(), index=X_new.index,
        name=table.at[candidate_id, "target"],
    )


def portfolio(ptfs, X=None, y=None):
    """
    Explore the fitted PTFs and their predictor requirements.

    With X, report predictor availability on new data.
    With X and y, also report calibration RMSE.

    Parameters
    ----------
    ptfs : dict
        Evaluated or saved portfolio.
    X : pd.DataFrame or None
        Predictor values for new observations.
    y : one-dimensional array-like or None
        Finite observed calibration targets in the same row order as X.
        If a pandas Series, its index must match X.index.
    
    Returns
    -------
    pd.DataFrame
        Portfolio table with application availability and
        calibration RMSE when requested.
    """
    columns = ["candidate_id", "target", "learner", "predictors", "p",
               "A_train", "RMSE_test"]
    table = ptfs["portfolio"][columns].sort_values(
        "candidate_id", kind="stable", ignore_index=True,
    )
    table["predictors"] = table.predictors.map(list)

    if y is not None and X is None:
        raise ValueError("Calibration y requires X")
    if X is None:
        return table
    if len(X) == 0:
        raise ValueError("X must be nonempty")

    if y is not None:
        if isinstance(y, pd.Series) and not y.index.equals(X.index):
            raise ValueError("Calibration y index must match X in row order")
        observed = np.asarray(y, dtype=float)
        if observed.ndim != 1:
            raise ValueError("Calibration y must be one-dimensional")

    missing, availability = [], []

    for predictors in table.predictors:
        missing.append([name for name in predictors if name not in X])

        inputs = X.reindex(columns=predictors).replace(
            [np.inf, -np.inf], np.nan
        )
        availability.append(100.0 * inputs.notna().to_numpy().sum() / inputs.size)

    table["application_missing_predictors"] = missing
    table["application_input_availability"] = availability

    if y is not None:
        scores = []
        for candidate_id in table.candidate_id:
            predicted = predict(ptfs, X, candidate_id=candidate_id)
            score = root_mean_squared_error(observed, predicted)
            if not np.isfinite(score):
                raise ValueError("Nonfinite calibration RMSE")
            scores.append(score)

        table["calibration_RMSE"] = scores
        table["calibration_N"] = len(observed)

    return table


def recommend(ptfs, X, y):
    """
    Select the fitted PTF with the lowest calibration RMSE, without refitting.

    Evaluate the selected PTF on independent test data.

    Parameters
    ----------
    ptfs : dict
        Evaluated portfolio.
    X : pd.DataFrame
        Calibration predictors.
    y : one-dimensional array-like
        Observed calibration targets in the same row order as X.
        If a pandas Series, its index must match X.index.

    Returns
    -------
    dict
        Row of the portfolio table corresponding to the recommended PTF.
    """
    if X is None or y is None:
        raise ValueError("Recommendation requires X and y calibration data")
    table = portfolio(ptfs, X, y)
    return min(
        table.to_dict("records"),
        key=lambda row: (
            row["calibration_RMSE"],
            row["p"],
            -row["A_train"],
            tuple(sorted(row["predictors"])),
        ),
    )
