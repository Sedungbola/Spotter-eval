"""Tune the tree models on Jan-Jun only, then test them on Jul-Oct and unseen cities."""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import split
from compare_models import make_tree
from freight_model import AdditiveModel, FreightRateModel, base_features, clean, data_path, load

TRIALS = 14  # random settings per model, plus the defaults
TESTS = ["future-6", "future-7", "future-8", "cities-0", "cities-1", "cities-2"]
SPACE = {
    "XGBoost": dict(n_estimators=[300, 600, 1000], learning_rate=[0.03, 0.05, 0.1], max_depth=[3, 4, 5, 6, 8],
                    min_child_weight=[5, 20, 60], colsample_bytree=[0.6, 0.8, 1.0], reg_lambda=[1, 5, 20]),
    "LightGBM": dict(n_estimators=[300, 600, 1000], learning_rate=[0.03, 0.05, 0.1], num_leaves=[7, 15, 31, 63],
                     min_child_samples=[20, 50, 150], colsample_bytree=[0.6, 0.8, 1.0], reg_lambda=[1, 5, 20]),
    "Random Forest": dict(min_samples_leaf=[1, 2, 3, 5, 10], max_features=[0.4, 0.6, 0.8, 1.0], max_depth=[None, 12, 18]),
}


@lru_cache(maxsize=None)
def data():
    raw = load(data_path("train_test.csv"))
    d, y = clean(raw), raw["posted_rate"].to_numpy()
    return d, y, base_features(d), AdditiveModel().fit(d, y).keep


def mape(train, test, name, params) -> float:
    d, y, x, ok = data()
    if name == "Final model":
        p = FreightRateModel().fit(d[train], y[train]).predict(d[test])
    else:
        keep = AdditiveModel().fit(d[train], y[train]).keep  # fitted on training rows only
        p = np.exp(make_tree(name, **params).fit(x[train][keep], np.log(y[train][keep])).predict(x[test]))
    return float((np.abs(p / y[test] - 1))[ok[test]].mean() * 100)


def search(job) -> float:
    """Average error on two forward splits that both end by June."""
    month = data()[0]["date"].dt.month.to_numpy()
    return np.mean([mape(month <= n, (month > n) & (month <= n + 2), *job) for n in (3, 4)])


def test(job) -> float:
    fold, name, params = job
    return mape(*split(data()[0], fold), name, params)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    rng = np.random.default_rng(0)
    jobs = [(m, {}) for m in SPACE]
    for m, space in SPACE.items():
        jobs += [(m, {k: v[rng.integers(len(v))] for k, v in space.items()}) for _ in range(TRIALS)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        scores = list(pool.map(search, jobs))
        best = {m: min((s, i) for i, (s, j) in enumerate(zip(scores, jobs)) if j[0] == m)[1] for m in SPACE}
        final = [("Final model", "", {})]
        for m in SPACE:
            final += [(m, "default", {}), (m, "tuned", jobs[best[m]][1])]
        tests = [(f, m, p) for m, _, p in final for f in TESTS]
        errors = list(pool.map(test, tests))
    rows = [dict(model=m, settings=s, fold=f) for m, s, _ in final for f in TESTS]
    table = pd.DataFrame(rows).assign(mape_clean=errors)
    Path("results").mkdir(exist_ok=True)
    table.to_csv("results/tuning.csv", index=False, float_format="%.4f")
    Path("results/tuned_params.json").write_text(json.dumps({m: jobs[i][1] for m, i in best.items()}, indent=2) + "\n")
    for m in SPACE:
        d0 = scores[[j[0] for j in jobs].index(m)]
        print(m, f"Jan-Jun error: default {d0:.2f}, tuned {scores[best[m]]:.2f}", jobs[best[m]][1])
    table["test"] = table.fold.str.split("-").str[0]
    print(table.pivot_table(index=["model", "settings"], columns="test", values="mape_clean", aggfunc=["mean", "var"]).round(3))
