"""Backtest the model. Run one fold (`backtest.py future-8`) or all of them."""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from freight_model import AdditiveModel, FreightRateModel, clean, data_path, load

FOLDS = ["future-4", "future-5", "future-6", "future-7", "future-8", "random", "cities-0", "cities-1", "cities-2"]
VARIANTS = {
    "final": lambda: FreightRateModel(),
    "additive_only": lambda: AdditiveModel(),
    "no_time_trend": lambda: FreightRateModel(trend=False),
    "with_quote_signal": lambda: FreightRateModel(signal=True),
}


def split(d: pd.DataFrame, fold: str):
    kind, _, arg = fold.partition("-")
    month = d["date"].dt.month.to_numpy()
    if kind == "future":  # train on months <= n, test on the next two
        n = int(arg)
        return month <= n, (month > n) & (month <= n + 2)
    if kind == "random":
        test = np.random.default_rng(0).random(len(d)) < 0.2
        return ~test, test
    cities = np.random.default_rng(1).permutation(sorted(d["pickup"].unique()))
    held = cities[int(arg) * 8 : int(arg) * 8 + 8]
    unseen = (d["pickup"].isin(held) | d["delivery"].isin(held)).to_numpy()
    return ~unseen & (month <= 8), unseen & (month > 8)


def run(fold: str) -> list[dict]:
    raw = load(data_path("train_test.csv"))
    # Cleaning uses only same-day features, which are also known at predict time.
    d, y = clean(raw), raw["posted_rate"].to_numpy()
    train, test = split(d, fold)
    # Label-corruption flag used only for reporting; no model trains on it.
    ok = AdditiveModel().fit(d, y).keep[test]
    rows = []
    for name, make in VARIANTS.items():
        p = make().fit(d[train], y[train]).predict(d[test])
        err = np.abs(p - y[test])
        rows.append(dict(
            fold=fold, model=name, n_test=int(test.sum()),
            mae_clean=err[ok].mean(), mape_clean=(err / y[test])[ok].mean() * 100,
            bias_pct=np.log(p / y[test])[ok].mean() * 100,
            mae_all=err.mean(), mape_all=(err / y[test]).mean() * 100, rmse_all=np.sqrt((err**2).mean()),
        ))
    return rows


if __name__ == "__main__":
    folds = sys.argv[1:] or FOLDS
    with ProcessPoolExecutor(max_workers=3) as pool:
        table = pd.DataFrame([r for rows in pool.map(run, folds) for r in rows])
    Path("results").mkdir(exist_ok=True)
    if folds == FOLDS:
        table.to_csv("results/backtest.csv", index=False, float_format="%.4f")
    print(table.round(3).to_string(index=False))
