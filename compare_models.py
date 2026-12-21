"""Compare three tree models with the final model on the backtest splits."""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import FOLDS, split
from freight_model import AdditiveModel, FreightRateModel, base_features, clean, data_path, load


def make_tree(name: str, **params):
    """Default settings for each tree model, overridden by any given params."""
    return _default_tree(name).set_params(**params)


def _default_tree(name: str):
    if name == "XGBoost":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=6, min_child_weight=20,
                            subsample=0.8, colsample_bytree=0.8, reg_lambda=5, n_jobs=2, random_state=0)
    if name == "LightGBM":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5,
                             n_jobs=2, random_state=0, verbose=-1)
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(n_estimators=150, min_samples_leaf=3, max_features=0.6, n_jobs=2, random_state=0)


MODELS = ["XGBoost", "LightGBM", "Random Forest", "Final model", "Final with XGBoost"]


def run(job: tuple[str, str]) -> dict:
    fold, name = job
    raw = load(data_path("train_test.csv"))
    d, y = clean(raw), raw["posted_rate"].to_numpy()
    train, test = split(d, fold)
    ok = AdditiveModel().fit(d, y).keep[test]  # reporting only
    if name == "Final model":
        p = FreightRateModel().fit(d[train], y[train]).predict(d[test])
    else:
        # Same corrupted-label filter for every model, fitted on training rows only.
        base = AdditiveModel().fit(d[train], y[train])
        x, ly, k = base_features(d), np.log(y[train]), base.keep
        if name == "Final with XGBoost":
            x = x[FreightRateModel.STATIC]
            tree = make_tree("XGBoost").set_params(n_estimators=300, max_depth=4)
            tree.fit(x[train][k], (ly - base.predict_log(d[train]))[k])
            p = np.exp(base.predict_log(d[test]) + tree.predict(x[test]))
        else:
            p = np.exp(make_tree(name).fit(x[train][k], ly[k]).predict(x[test]))
    err, log_err = np.abs(p - y[test]), np.log(p / y[test])[ok] * 100
    return dict(fold=fold, model=name, mae_clean=err[ok].mean(), mape_clean=(err / y[test])[ok].mean() * 100,
                bias_pct=log_err.mean(), error_sd_pct=log_err.std(), mae_all=err.mean())


if __name__ == "__main__":
    jobs = list(product(sys.argv[1:] or FOLDS, MODELS))
    with ProcessPoolExecutor(max_workers=3) as pool:
        table = pd.DataFrame(pool.map(run, jobs))
    if not sys.argv[1:]:
        Path("results").mkdir(exist_ok=True)
        table.to_csv("results/model_comparison.csv", index=False, float_format="%.4f")
    print(table.pivot(index="fold", columns="model", values="mape_clean")[MODELS].round(2))
    print(table.pivot(index="fold", columns="model", values="bias_pct")[MODELS].round(2))
    f = table[table.fold.str.startswith("future")].groupby("model")
    print(f[["mae_clean", "mape_clean", "error_sd_pct"]].mean().join(f["mape_clean"].agg(["var", "std", "min", "max"])).loc[MODELS].round(3))
