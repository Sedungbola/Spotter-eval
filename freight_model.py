"""Features, cleaning and models for freight rate prediction (target: log rate)."""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

EQUIPMENT = ["Dry Van", "Reefer", "Flatbed"]
COORDS = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
OUTLIER_LOG_RESIDUAL = 0.45  # clean residuals are within ~0.3; corrupted labels start at ~0.7


def data_path(name: str) -> Path:
    """Find a file under the brief's layout (data/train_test.csv) or as supplied (train-test.csv)."""
    options = [Path("data") / name, Path(name.replace("_", "-"))]
    for path in options:
        if path.is_file():
            return path
    raise FileNotFoundError(f"none of these exist: {', '.join(map(str, options))}")


def load(path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    """Repair inputs. Uses only features, never the target, and no quote_signal."""
    d = frame.copy()
    # Negative weights carry a flipped sign: their rates match |weight|.
    d["weight"] = d["weight"].abs()
    d["weight"] = d["weight"].fillna(31_300.0)
    # market_index is close to a daily series (within-day sd ~0.025).
    d["mi_day"] = d.groupby("date")["market_index"].transform("median")
    d["market_index"] = d["market_index"].fillna(d["mi_day"])
    return d


def days_to_quarter_end(date: pd.Series) -> np.ndarray:
    return ((date + pd.offsets.QuarterEnd(0)) - date).dt.days.to_numpy(float)


def base_features(d: pd.DataFrame, trend: bool = True) -> pd.DataFrame:
    """Calendar inputs are limited to ones that still have meaning in Nov/Dec."""
    x = pd.DataFrame(index=d.index)
    x["log_dist"] = np.log(d["distance"])
    x["weight"] = d["weight"] / 1e4
    for e in EQUIPMENT[1:]:
        x[e] = (d["equipment"] == e).astype(float)
    x["mi"] = d["market_index"]
    x["mi_day"] = d["mi_day"]
    x["dow"] = d["date"].dt.dayofweek
    x["dqe"] = np.minimum(days_to_quarter_end(d["date"]), 35)
    for c in COORDS:
        x[c] = d[c]
    if trend:
        x["t"] = (d["date"] - pd.Timestamp("2025-01-01")).dt.days / 365
    return x


def design(d: pd.DataFrame, trend: bool = True) -> np.ndarray:
    """Design matrix for the additive log-rate model."""
    b = base_features(d, trend)
    ld = b["log_dist"] - 6.8
    w = b["weight"] - 3.1
    cols = [ld, w, w**2, w * ld]
    cols += [(b["log_dist"] - k).clip(lower=0) for k in (4.6, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5)]
    for e in EQUIPMENT[1:]:
        cols += [b[e], b[e] * ld, b[e] * w]
    cols += [b["mi"], b["mi_day"]]
    cols += [(b["dow"] == j).astype(float) for j in range(1, 7)]
    cols += [(k - b["dqe"]).clip(lower=0) / 10 for k in (7, 14, 21, 28)]
    mi, ramp = b["mi"] - 1, (28 - b["dqe"]).clip(lower=0) / 10
    cols += [mi * ld, ramp * ld]
    for e in EQUIPMENT[1:]:
        cols += [mi * b[e], ramp * b[e]]
    if trend:
        cols += [b["t"], np.sin(2 * np.pi * b["t"]), np.cos(2 * np.pi * b["t"])]
    # Smooth map of regional price level, by location so unseen cities work.
    for p in ("pickup", "delivery"):
        # Laredo lies south of every training city; hold the map flat beyond the
        # southern edge (28.36) instead of extrapolating a cubic.
        la = (d[f"{p}_lat"].clip(lower=28.35) - 36) / 5
        lo = (d[f"{p}_lon"] + 91) / 14
        cols += [la, lo, la * lo, la**2, lo**2, la**3, la**2 * lo, la * lo**2, lo**3]
    return np.column_stack([np.asarray(c, float) for c in cols])


class AdditiveModel:
    """Ridge on log(rate), iteratively dropping corrupted labels."""

    def __init__(self, trend: bool = True, alpha: float = 1.0):
        self.trend, self.alpha = trend, alpha

    def fit(self, d: pd.DataFrame, rate) -> "AdditiveModel":
        y = np.log(np.asarray(rate, float))
        x = design(d, self.trend)
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-9
        x = (x - self.mu) / self.sd
        keep = np.ones(len(y), bool)
        for _ in range(15):
            self.b0 = y[keep].mean()
            m = x[keep].mean(0)
            xc = x[keep] - m
            self.coef = np.linalg.solve(
                xc.T @ xc + self.alpha * np.eye(x.shape[1]), xc.T @ (y[keep] - self.b0)
            )
            self.b0 -= m @ self.coef
            new = np.abs(y - self.b0 - x @ self.coef) < OUTLIER_LOG_RESIDUAL
            if (new == keep).all():
                break
            keep = new
        self.keep = keep
        return self

    def predict_log(self, d: pd.DataFrame) -> np.ndarray:
        return self.b0 + (design(d, self.trend) - self.mu) / self.sd @ self.coef

    def predict(self, d: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log(d))


class FreightRateModel:
    """Additive model for level and time, plus LightGBM on its residuals.

    Trees see only load attributes (no dates), so they cannot learn a time
    level that they would then freeze when predicting later months.
    """

    STATIC = ["log_dist", "weight", *EQUIPMENT[1:], *COORDS]
    PARAMS = dict(
        objective="l2", learning_rate=0.05, num_leaves=15, min_child_samples=100,
        feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5,
        verbose=-1, num_threads=2, seed=0, deterministic=True, force_row_wise=True,
    )

    def __init__(self, trend: bool = True, rounds: int = 300, signal: bool = False):
        self.trend, self.rounds, self.signal = trend, rounds, signal

    def _static(self, d: pd.DataFrame) -> pd.DataFrame:
        f = base_features(d, False)[self.STATIC]
        return f.assign(quote_signal=d["quote_signal"]) if self.signal else f

    def fit(self, d: pd.DataFrame, rate) -> "FreightRateModel":
        self.base = AdditiveModel(self.trend).fit(d, rate)
        self.keep = k = self.base.keep
        resid = np.log(np.asarray(rate, float)) - self.base.predict_log(d)
        self.trees = lgb.train(self.PARAMS, lgb.Dataset(self._static(d)[k], resid[k]), self.rounds)
        return self

    def predict(self, d: pd.DataFrame) -> np.ndarray:
        return np.exp(self.base.predict_log(d) + self.trees.predict(self._static(d)))
