# PTF-builder — API reference

See the [README](README.md) for a quick start and the [tutorial](examples/tutorial.ipynb) for a guided example.

## Functions

| Function | What it does |
| --- | --- |
| [`search_ptfs`](#search_ptfs) | Search for predictor configurations and hyperparameters. |
| [`finalize_ptfs`](#finalize_ptfs) | Build and fit a PTF portfolio. |
| [`evaluate_test`](#evaluate_test) | Evaluate the fitted PTFs on a test set. |
| [`save_portfolio`](#save_portfolio) | Save a portfolio. |
| [`load_portfolio`](#load_portfolio) | Load a saved portfolio. |
| [`portfolio`](#portfolio) | Explore the PTFs and their predictor requirements. |
| [`predict`](#predict) | Predict a soil property with a chosen PTF. |
| [`recommend`](#recommend) | Choose a PTF using labelled calibration data. |
| [`evaluate_candidate`](#evaluate_candidate) | Evaluate a given predictor configuration. |

[Common settings](#common-settings): [data and CV](#data-and-cross-validation) · [predictor space](#predictor-space) · [learners](#learners-and-preprocessing) · [hyperparameters](#hyperparameter-spaces) · [TPE settings](#tpe-settings)

The examples assume `import ptf_builder as ptf` and prepared DataFrames. See the tutorial for a complete walkthrough.

## Build and evaluate a portfolio

### search_ptfs

Search for predictor configurations and hyperparameters using multi-objective optimization (TPE).

```python
study = ptf.search_ptfs(train_set, target="y", space=space, seed=0, n_trials=40)
```

**Signature**

```python
search_ptfs(
    train_set, *, target, space, seed, n_trials, learner="extra_trees",
    groups=None, cv_folds=3, cv_seed=0, model_seed=123,
    output=None, resume=False, max_new_trials=None, hyperparameter_space=None,
    n_startup_trials=10, n_ei_candidates=24, multivariate=False, group=False,
)
```

**Parameters**

| Parameter | Default | Description |
| --- | --- | --- |
| `train_set` | Required | Training DataFrame with observed target values. |
| `target` | Required | Target column name. |
| `space` | Required | [Predictor groups and options](#predictor-space). |
| `seed` | Required | Search seed (nonnegative integer). |
| `n_trials` | Required | Total number of trials (positive integer). |
| `learner` | `"extra_trees"` | Built-in learner name or unfitted sklearn-compatible estimator. See [learners](#learners-and-preprocessing). |
| `groups` | `None` | Observation-group column for grouped CV; `None` uses shuffled KFold. |
| `cv_folds` | `3` | Number of cross-validation folds. |
| `cv_seed` | `0` | Seed for shuffled KFold; unused with groups. |
| `model_seed` | `123` | Random seed for built-in learners. |
| `output` | `None` | Directory for saving the study; if `None`, no file is saved. |
| `resume` | `False` | Resume a saved search. |
| `max_new_trials` | `None` | Maximum additional trials in this call; `None` runs all remaining trials. |
| `hyperparameter_space` | `None` | [Hyperparameter search space](#hyperparameter-spaces). |
| `n_startup_trials` | `10` | Number of initial random trials. |
| `n_ei_candidates` | `24` | Number of candidates considered by TPE for each proposal. |
| `multivariate` | `False` | Enable multivariate TPE. |
| `group` | `False` | Enable grouped multivariate TPE; requires `multivariate=True`. |

See [common settings](#common-settings) for CV, learners and optimization.

**Returns**

An Optuna `Study` with the search results.

```python
study.trials_dataframe()  # All trials
study.best_trials         # Non-dominated trials
```

Each trial records `user_attrs["predictors"]`, `params` and three objective values: RMSE, negative availability and predictor count. The trial-level front may contain repeated predictor configurations.

**Saving and resuming a search**

```python
settings = dict(target="y", space=space, seed=0, n_trials=40)
saved_study = ptf.search_ptfs(train_set, **settings, output="search", max_new_trials=10)
saved_study = ptf.search_ptfs(train_set, **settings, output="search", resume=True)
```

`output` saves the study as `study.joblib`. To resume a search, use `resume=True` with the same directory, data, settings and library versions. Use a separate output directory for each search and only resume from trusted files.

### finalize_ptfs

Combine completed searches, keep the best trial per predictor configuration, optionally tune the hyperparameters further, and fit the final Pareto PTFs on the full train set.
Without retuning, the search scores are reused. The final Pareto front is relative to the configurations considered.

```python
ptfs = ptf.finalize_ptfs(train_set, studies=[study], hpo_trials=4)
```

**Signature**

```python
finalize_ptfs(
    train_set, *, studies, hpo_trials=None, tuning_seed=0, learner=None,
    n_startup_trials=20, n_ei_candidates=64, multivariate=True, group=True,
    cv_folds=None, return_evaluated=False, n_jobs=1,
)
```

**Parameters**

| Parameter | Default | Description |
| --- | --- | --- |
| `train_set` | Required | Same training DataFrame as used in the search, with identical row order. |
| `studies` | Required | Complete studies returned by `search_ptfs`, with identical search settings except for the search seed. |
| `hpo_trials` | `None` | Number of tuning trials per initial Pareto configuration, including the best hyperparameters from the search. Use a nonnegative integer; `0` skips retuning. Ignored if the hyperparameter space is empty.|
| `tuning_seed` | `0` | Seed for hyperparameter tuning (`None` leaves it unseeded). |
| `learner` | `None` | Inferred from the studies for built-in learners. For custom learners, supply the original estimator or pipeline. |
| `n_startup_trials` | `20` | Number of initial random trials. |
| `n_ei_candidates` | `64` | Number of candidates considered by TPE for each proposal. |
| `multivariate` | `True` | Enable multivariate TPE. |
| `group` | `True` | Enable grouped multivariate TPE; requires `multivariate=True`. |
| `cv_folds` | `None` | Number of folds for retuning; `None` reuses the search fold count. Ignored without retuning. |
| `return_evaluated` | `False` | Also return the initial Pareto configurations, including those excluded after retuning. |
| `n_jobs` | `1` | Number of parallel workers for retuning configurations. |

When using the same CV folds, retuning keeps the original hyperparameters if no improvement is found. If the folds change, only the new CV scores are used.

**Examples: combine searches or skip retuning**

```python
# Combine searches
study_1 = ptf.search_ptfs(train_set, target="y", space=space, seed=1, n_trials=40)
ptfs = ptf.finalize_ptfs(train_set, studies=[study, study_1], hpo_trials=4)
```

```python
# Skip retuning
ptfs = ptf.finalize_ptfs(train_set, studies=[study], hpo_trials=0)
```

**Returns**

A dictionary with:

| Key | Contents |
| --- | --- |
| `portfolio` | Final PTF table. |
| `models` | Fitted models keyed by PTF ID. |
| `inputs` | Search settings. |
| `studies` | Study names and seeds. |
| `tuning` | Retuning settings, or `None`. |
| `train_groups` | Training group IDs, or `None`. |

The portfolio table contains :

| Columns | Meaning |
| --- | --- |
| `candidate_id`, `target`, `learner` | PTF identifier, target and learning algorithm. |
| `predictors`, `p`, `A_train` | Predictor configuration, count and availability. |
| `RMSE_mo`, `mo_params` | CV RMSE and hyperparameters from the search. |
| `RMSE_cv`, `best_params` | Final CV RMSE and selected hyperparameters. |
| `mo_trial`, `study_name`, `search_seed` | Origin of the configuration. |
| `tuning_trials`, `tuning_best_trial` | Hyperparameter tuning results. |

With `return_evaluated=True`, returns `(ptfs, evaluated)`, where `evaluated` contains all initial Pareto configurations and an `in_final_portfolio` column. Only final portfolio members are fitted.
PTF IDs are provisional until test evaluation. When comparing tables before and after test evaluation, match PTFs by predictor configuration rather than ID.

### evaluate_test

Evaluate all fitted PTFs on the same independent test observations, without refitting or changing portfolio membership.

```python
ptfs = ptf.evaluate_test(ptfs, test_set)
```

**Signature**

```python
evaluate_test(ptfs, test_set, *, return_predictions=False)
```

**Parameters**

| Parameter | Default | Description |
| --- | --- | --- |
| `ptfs` | Required | Unevaluated portfolio returned by `finalize_ptfs`. |
| `test_set` | Required | Independent test DataFrame with observed targets. |
| `return_predictions` | `False` | Also return individual test predictions. |

Provide the unevaluated dictionary from `finalize_ptfs` and a test set with observed targets, required predictor columns (missing values allowed) and the group column if used. Declared groups must be disjoint. Without groups, observation overlap is not checked.

**Returns**

A new dictionary sharing the fitted models. The portfolio table has five additional columns:

| Column | Meaning |
| --- | --- |
| `RMSE_test` | Test RMSE. |
| `Bias_test` | Mean prediction minus observation. |
| `R2_test` | Coefficient of determination (R²). |
| `n_rows` | Number of test observations. |
| `n_independent_units` | Number of groups, or rows if no groups are declared. |

PTFs are numbered by increasing test RMSE (`PTF01`, `PTF02`, …). Exact ties favour fewer predictors, higher training availability, then the lexicographically sorted predictor names. This ranking describes performance on the test set and does not determine which PTF to use for a new application.

To obtain individual predictions, use this call **instead of** the previous evaluation call, on the unevaluated portfolio:

```python
ptfs, predictions = ptf.evaluate_test(ptfs, test_set, return_predictions=True)
```

Returns `(ptfs, predictions)`. The prediction DataFrame contains `candidate_id`, `row_index` (zero-based position in the test set), `group_id` if groups are used, `observed` and `predicted`. IDs match the evaluated table; prediction rows retain their original order.

An evaluated portfolio cannot be evaluated again. Loading and calibration preserve IDs.

## Save and load

Portfolios can be saved in two formats:

| Format | Use |
| --- | --- |
| Joblib (`.joblib`) | Saving and loading models from trusted sources. |
| Skops (`.skops`) | Sharing models with additional security checks when loading. |

Skops is optional. From the repository root, install it with:

```bash
pip install ".[skops]"
```

To install both LightGBM and Skops:

```bash
pip install ".[lightgbm,skops]"
```

### save_portfolio

Save the evaluated portfolio and fitted models.

```python
ptf.save_portfolio(ptfs, "ptfs.joblib")
```

Or use Skops:

```python
ptf.save_portfolio(ptfs, "ptfs.skops")
```

**Signature**

```python
save_portfolio(ptfs, path)
```

**Parameters**

| Parameter | Default | Description |
| --- | --- | --- |
| `ptfs` | Required | Evaluated portfolio. |
| `path` | Required | File path (string or `Path`) ending in `.joblib` or `.skops`. |

**Returns**

`None`. Saves `portfolio` (the seven columns under [`portfolio`](#portfolio)) and `models`. Test RMSE must be finite. Keep the full dictionary for additional results.

**Create parent directories beforehand; existing files can be overwritten.** 

### load_portfolio

Load a saved PTF portfolio.

```python
ptfs = ptf.load_portfolio("ptfs.joblib")
```

**Signature**

```python
load_portfolio(path, *, trusted=None)
```

**Parameters**

| Parameter | Default | Description |
| --- | --- | --- |
| `path` | Required | File path (string or `Path`) ending in `.joblib` or `.skops`. |
| `trusted` | `None` | Additional types or functions explicitly trusted when loading a Skops file. Not supported for Joblib files. |

**Returns**

A dictionary with `portfolio` and `models`, regardless of the file format.

**Loading Skops portfolios**

Skops checks the types and functions contained in the file before loading. Components not trusted by default require explicit approval.

To inspect these components:

```python
import skops.io as sio

sio.get_untrusted_types(file="ptfs.skops")
```

For example, an Extra Trees portfolio built with PTF-builder may require:

```python
ptfs = ptf.load_portfolio(
    "ptfs.skops",
    trusted=[
        "ptf_builder.core._finite",
        "ptf_builder.core._categorical_na",
        "sklearn.compose._column_transformer.make_column_selector",
        "sklearn.tree._tree.Tree",
    ],
)
```

The required components depend on the fitted models and their preprocessing. Only approve components you have reviewed and trust. Custom learners may require additional components and may not be supported by Skops.

**Security and compatibility**

- Only load files from trusted sources.
- Joblib deserialization can execute arbitrary code.
- Skops provides additional security checks when loading.
- Use the same library versions as in the training environment. Cross-version model compatibility is not guaranteed.

See the [scikit-learn model persistence documentation](https://scikit-learn.org/stable/model_persistence.html) and the [Skops documentation](https://skops.readthedocs.io/en/stable/persistence.html) for details.

## Inspect and apply a portfolio

### portfolio

Explore the available fitted PTFs and their predictor requirements.

```python
table = ptf.portfolio(ptfs)
```

**Signature**

```python
portfolio(ptfs, X=None, y=None)
```

**Parameters**

| Parameter | Default | Description |
| --- | --- | --- |
| `ptfs` | Required | Evaluated or saved portfolio. |
| `X` | `None` | DataFrame of predictor values for new observations. |
| `y` | `None` | Finite observed calibration targets in the same row order as X, with matching indexes if provided as a pandas Series. |

**Returns**

A DataFrame sorted by PTF ID:

| Column | Meaning |
| --- | --- |
| `candidate_id` | PTF identifier. |
| `target`, `learner` | Target property and learning algorithm. |
| `predictors`, `p` | Predictor names and their number. |
| `A_train` | Predictor availability on the train set (%). |
| `RMSE_test` | RMSE on the reference test set. |

To inspect predictor availability on new data:

```python
table = ptf.portfolio(ptfs, X_new)
```

This adds `application_missing_predictors` (absent columns, not columns containing NA) and `application_input_availability` (observed required cells, %).

To compare PTFs on labelled calibration data:

```python
table = ptf.portfolio(ptfs, X_cal, y_cal)
```

This adds `calibration_RMSE` and `calibration_N`. All PTFs are evaluated on the same calibration observations. The original test scores remain unchanged.

### predict

Predict a soil property with a chosen PTF.

```python
predictions = ptf.predict(ptfs, X_new, candidate_id="PTF01")
```

**Signature**

```python
predict(ptfs, X_new, *, candidate_id)
```

**Parameters**

| Parameter | Default | Description |
| --- | --- | --- |
| `ptfs` | Required | Fitted portfolio (before or after test evaluation, or loaded from file). |
| `X_new` | Required | DataFrame of predictor values for new observations. |
| `candidate_id` | Required | Identifier of the chosen PTF. |

Use the same predictor definitions, units and compatible types as during training. Extra columns are ignored; missing columns are filled with NA (warning).

**Returns**

A numeric pandas Series (one finite prediction per row), preserving the index and target name.

### recommend

Choose a fitted PTF using labelled calibration data.

```python
selected = ptf.recommend(ptfs, X_cal, y_cal)
```

**Signature**

```python
recommend(ptfs, X, y)
```

**Parameters**

| Parameter | Default | Description |
| --- | --- | --- |
| `ptfs` | Required | Evaluated or saved portfolio. |
| `X` | Required | Calibration predictor DataFrame. |
| `y` | Required | Observed calibration targets in the same row order as `X`. |

**Returns**

The row of `portfolio(ptfs, X, y)` with the lowest calibration RMSE as a dictionary. Ties: fewer predictors, higher training availability, then sorted predictor names.

Use the selected PTF for prediction:

```python
predictions = ptf.predict(ptfs, X_new, candidate_id=selected["candidate_id"])
```

No refitting. Evaluate the selected PTF on independent data, not the calibration set. Without observed targets, choose a PTF explicitly.

## Evaluate a given predictor configuration

### evaluate_candidate

Evaluate a fixed predictor configuration by cross-validation, with optional hyperparameter tuning.

```python
result = ptf.evaluate_candidate(
    train_set, target="y", predictors=["sand", "clay"], hpo_trials=10,
)
```

**Signature**

```python
evaluate_candidate(
    train_set, *, target, predictors, hpo_trials=None, learner="extra_trees",
    groups=None, cv_folds=3, cv_seed=0, tuning_seed=0, model_seed=123,
    hyperparameter_space=None, n_startup_trials=20, n_ei_candidates=64,
    multivariate=True, group=True, initial_params=None,
)
```

**Parameters**

| Parameter | Default | Description |
| --- | --- | --- |
| `train_set` | Required | Training DataFrame with observed target values. |
| `target` | Required | Target column name. |
| `predictors` | Required | Nonempty sequence of unique predictor column names. |
| `hpo_trials` | `None` | Number of tuning trials; a positive integer is required when the hyperparameter space is nonempty. Ignored otherwise. |
| `learner` | `"extra_trees"` | Built-in learner name or unfitted sklearn-compatible estimator. See [learners](#learners-and-preprocessing). |
| `groups` | `None` | Observation-group column for grouped CV; `None` uses shuffled KFold. |
| `cv_folds` | `3` | Number of cross-validation folds. |
| `cv_seed` | `0` | Seed for shuffled KFold; unused with groups. |
| `tuning_seed` | `0` | Seed for hyperparameter tuning (`None` leaves it unseeded). |
| `model_seed` | `123` | Random seed for built-in learners. |
| `hyperparameter_space` | `None` | [Hyperparameter search space](#hyperparameter-spaces). |
| `n_startup_trials` | `20` | Number of initial random trials. |
| `n_ei_candidates` | `64` | Number of candidates considered by TPE for each proposal. |
| `multivariate` | `True` | Enable multivariate TPE. |
| `group` | `True` | Enable grouped multivariate TPE; requires `multivariate=True`. |
| `initial_params` | `None` | Complete compatible hyperparameter combination to evaluate first. Counts as one tuning trial. |

To evaluate a configuration without tuning, use `hyperparameter_space={}`.

**Returns**

A dictionary:

| Key | Meaning |
| --- | --- |
| `predictors`, `p` | Predictor names and count. |
| `predictor_availability` | Availability before preprocessing (%). |
| `rmse` | Pooled CV RMSE for the retained hyperparameters. |
| `oof`, `fold` | Series of out-of-fold predictions and zero-based fold numbers, with the original index. |
| `best_params`, `best_trial` | Retained parameters and trial number (`{}` and `None` without tuning). |
| `trials` | Trial DataFrame (`number`, `value`, `params_*`, `state`); empty without tuning. |

This function returns CV results, not a fitted model or independent test score.

## Common settings

### Data and cross-validation

Use pandas DataFrames with unique column names and observed, finite numeric targets. Prepare independent train and test sets before using PTF-builder. For grouped observations, split by the appropriate sampling unit and use the corresponding group column for CV.

| Argument | Meaning |
| --- | --- |
| `groups=None` | Use shuffled KFold when `None`, or GroupKFold when a group column is supplied. Group identifiers must not be missing. |
| `cv_folds=3` | Number of folds. Use the same folds to compare configurations. |
| `cv_seed=0` | Integer seed for shuffled KFold; unused with groups. |
| `model_seed=123` | Seed for built-in learners. Custom learners retain their own settings. |
| `tuning_seed=0` | Seed for fixed-design hyperparameter tuning (`None` allows unseeded tuning). |

Use seeds supported by the libraries; different search seeds diversify exploration. Keep the data and row order unchanged when comparing searches.

Objectives: RMSE from all out-of-fold predictions (minimize; equal weight per observation), availability (maximize), number of original predictors (minimize). Availability is the percentage of observed required cells before preprocessing, treating numeric infinities as missing values. The target cannot be a predictor or group column.

### Predictor space

Define a dictionary of predictor groups and named options:

```python
space = {
    "depth": {"OFF": (), "BOUNDS": ("top", "bottom")},
    "psd": {"OFF": (), "PSD": ("sand", "silt", "clay")},
}
```

Select one option per group. An empty option makes a group optional. Groups are disjoint; options contain unique predictors and represent distinct sets within each group. Exclude the empty design. Predictor order follows the dictionary.

### Learners and preprocessing

| `learner` | Preprocessing |
| --- | --- |
| `"extra_trees"`, `"random_forest"` | One-hot encoding of categorical predictors (unknown categories ignored). |
| `"lightgbm"` | Native handling of categorical predictors. |
| Custom estimator or pipeline | Uses its own preprocessing and parameters. |

Built-in learners handle missing predictor values without imputation. Preprocessing is fitted within each CV training fold.

Custom learners must be compatible with scikit-learn and handle missing values when present, either natively or through imputation. Supply the same unfitted learner with the same settings for search, resume and finalization. Custom learners must support serialization when saving portfolios or using parallel retuning.

To choose another built-in learner, use `learner="random_forest"` or `learner="lightgbm"` in `search_ptfs` or `evaluate_candidate`.

LightGBM is optional. From the local repository root, install it with:

```sh
pip install ".[lightgbm]"
```

### Hyperparameter spaces

- `hyperparameter_space=None`: built-in defaults, or no tuning for custom learners.
- `hyperparameter_space={}`: disable hyperparameter tuning for any learner (predictor search still runs).
- A nonempty dictionary of Optuna distributions replaces the defaults. Use scikit-learn parameter names such as `model__alpha` for custom pipelines.

For example, to tune only the number of trees:

```python
from optuna.distributions import IntDistribution

hyperparameter_space = {"n_estimators": IntDistribution(100, 300)}
study = ptf.search_ptfs(
    train_set, target="y", space=space, seed=0, n_trials=40,
    hyperparameter_space=hyperparameter_space,
)
```

**Default hyperparameter search spaces**

| Hyperparameter | Extra Trees | Random Forest | LightGBM |
| --- | --- | --- | --- |
| `n_estimators` | 300–800 | 300–800 | 300–800 |
| `max_features` | 0.3–0.8 | 0.3–0.7 | — |
| `min_samples_leaf` | 1–15 | 2–15 | — |
| `max_depth` | 6–30 | 6–30 | 3–12 |
| `learning_rate` | — | — | 0.01–0.1 (log) |
| `num_leaves` | — | — | 16–128 |
| `min_child_samples` | — | — | 5–50 |
| `colsample_bytree` | — | — | 0.6–1.0 |
| `reg_lambda` | — | — | 0.01–10 (log) |
| `reg_alpha` | — | — | 0.001–1 (log) |

Tree counts, depths, leaf sizes and numbers of leaves use inclusive `IntDistribution`; other ranges use continuous `FloatDistribution`. `CategoricalDistribution` is also supported. Defaults are not universally optimal.

### TPE settings

| Argument | Search | Hyperparameter tuning | Meaning |
| --- | --- | --- | --- |
| `n_startup_trials` | 10 | 20 | Initial random trials (capped by `hpo_trials` for fixed designs). |
| `n_ei_candidates` | 24 | 64 | Candidates considered internally by Optuna, not additional CV fits. |
| `multivariate` | `False` | `True` | Multivariate TPE sampling. |
| `group` | `False` | `True` | Optuna group setting; requires `multivariate=True`. |

See the [Optuna TPESampler documentation](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html) for details.
