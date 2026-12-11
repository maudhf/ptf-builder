[![PyPI](https://img.shields.io/pypi/v/ptf-builder)](https://pypi.org/project/ptf-builder/)
[![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue)](https://www.python.org/)
[![Tests](https://github.com/maudhf/ptf-builder/actions/workflows/tests.yml/badge.svg)](https://github.com/maudhf/ptf-builder/actions/workflows/tests.yml)
[![License](https://img.shields.io/badge/license-GPL--3.0--only-blue)](https://github.com/maudhf/ptf-builder/blob/main/LICENSE)

# PTF-builder: Building pedotransfer functions

> PTF-builder is a Python package for building pedotransfer functions (PTFs) from soil data using multi-objective optimization.
>
> Rather than building a single PTF, the package provides a portfolio of models to suit different application needs.
>
> With PTF-builder, you can:
> - **Work with different soil datasets, target properties and learning algorithms.**
> - **Explore predictor configurations** based on soil knowledge.
> - **Keep observations with missing predictors** during model development.
> - **Build PTF portfolios** balancing prediction error, predictor availability and parsimony.
> - **Select a PTF** suited to your application without refitting the models.

## 📖 Documentation and tutorials

Start with the Quickstart below, explore the [tutorial](https://github.com/maudhf/ptf-builder/blob/main/examples/tutorial.ipynb) for a complete example, or refer to the [API documentation](https://github.com/maudhf/ptf-builder/blob/main/API.md).

## 🛠 Installation

```bash
pip install ptf-builder
```

## ⚡ Quickstart

### Building a PTF portfolio

Prepare two independent pandas DataFrames, `train_set` and `test_set`, with observed target values.

Define your predictor space:

```python
import ptf_builder as ptf

space = {
    "depth": {"OFF": (), "BOUNDS": ("top", "bottom")},
    "psd": {"OFF": (), "PSD": ("sand", "silt", "clay")},
    "carbon": {"OFF": (), "OC": ("organic_carbon",)},
}
```

Search for promising PTFs:

```python
study = ptf.search_ptfs(
    train_set, target="y", space=space,
    learner="extra_trees", 
    groups="profile_id", # For independent observations, simply omit groups.
    seed=0, n_trials=40,
)
```

Build, evaluate and save the portfolio:

```python
ptfs = ptf.finalize_ptfs(train_set, studies=[study], hpo_trials=4)
ptfs = ptf.evaluate_test(ptfs, test_set)
ptf.save_portfolio(ptfs, "ptfs.joblib")
```

PTF-builder supports Extra Trees, Random Forest and LightGBM, as well as your own scikit-learn models and pipelines.

Portfolios can be saved in either Joblib or Skops format. See the [API documentation](https://github.com/maudhf/ptf-builder/blob/main/API.md) for security and compatibility considerations.


### Using a fitted portfolio

Load a portfolio and explore the available PTFs:

```python
ptfs = ptf.load_portfolio("ptfs.joblib")
ptf.portfolio(ptfs)
```

Choose a PTF to predict new soil properties:

```python
predictions = ptf.predict(ptfs, X_new, candidate_id="PTF01")
```

If you have labelled calibration data, you can select a PTF without refitting:

```python
selected = ptf.recommend(ptfs, X_cal, y_cal)
predictions = ptf.predict(ptfs, X_new, candidate_id=selected["candidate_id"])
```

## 🧪 Tests

With pytest, LightGBM and Skops installed:

```bash
python -m pytest tests/
```

## 📜 Citation

*Rethinking pedotransfer function design as a multi-objective optimization problem* (manuscript in preparation).

## License

PTF-builder is licensed under the GNU General Public License version 3 (GPL-3.0-only). See [LICENSE](https://github.com/maudhf/ptf-builder/blob/main/LICENSE).
