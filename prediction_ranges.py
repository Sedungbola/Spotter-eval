"""Build 90% prediction ranges from forward-test errors and check them on Sep-Oct."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import split
from freight_model import AdditiveModel, FreightRateModel, clean, data_path, load

LEVEL = 0.90


def errors(fold: str) -> pd.DataFrame:
    raw = load(data_path("train_test.csv"))
    d, y = clean(raw), raw["posted_rate"].to_numpy()
    train, test = split(d, fold)
    p = FreightRateModel().fit(d[train], y[train]).predict(d[test])
    ok = AdditiveModel().fit(d, y).keep[test]  # reporting only
    return pd.DataFrame(dict(log_err=np.log(y[test] / p), ok=ok))


def width(e: pd.DataFrame) -> float:
    """Half-width in log terms, using all loads including corrupted rates."""
    return float(np.quantile(e["log_err"].abs(), LEVEL, method="higher"))


if __name__ == "__main__":
    # Test periods May-Jun, Jul-Aug and Sep-Oct do not overlap.
    with ProcessPoolExecutor(max_workers=3) as pool:
        may_jun, jul_aug, sep_oct, *cities = pool.map(errors, ["future-4", "future-6", "future-8", "cities-0", "cities-1", "cities-2"])
    w = width(pd.concat([may_jun, jul_aug]))
    final = width(pd.concat([may_jun, jul_aug, sep_oct]))
    city = pd.concat(cities)
    out = pd.DataFrame([dict(
        checked_width_pct=np.expm1(w) * 100, coverage_all=(sep_oct.log_err.abs() <= w).mean() * 100,
        coverage_valid=(sep_oct[sep_oct.ok].log_err.abs() <= w).mean() * 100,
        coverage_unseen_cities=(city.log_err.abs() <= w).mean() * 100, final_width_pct=np.expm1(final) * 100)])
    Path("results").mkdir(exist_ok=True)
    out.to_csv("results/range_check.csv", index=False, float_format="%.4f")
    print(out.round(2).T)
    pred = pd.read_csv("validation_predictions.csv")
    pred["low"], pred["high"] = (pred.predicted_rate * np.exp(-final)).round(2), (pred.predicted_rate * np.exp(final)).round(2)
    pred.to_csv("results/prediction_ranges.csv", index=False)
