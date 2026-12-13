"""Feature engineering shared by training (batch) and serving (streaming).

`build_features` (pandas, vectorised) and `window_features` (numpy, one machine
window) must stay numerically identical; tests/test_features.py enforces parity.
Both are NaN-aware and reset at gaps in the data (e.g. after a repair).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .config import GAP_RESET_SECONDS, LONG_WINDOW, SENSORS, SHORT_WINDOW

_PER_SENSOR = ("last", "mean_s", "std_s", "mean_l", "delta")
FEATURE_NAMES: list[str] = [f"{s}_{k}" for s in SENSORS for k in _PER_SENSOR] + ["missing_frac"]


def nan_mean(window: np.ndarray) -> np.ndarray:
    """Column-wise mean ignoring NaN; all-NaN columns give NaN without warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(window, axis=0)


def _last_valid(window: np.ndarray) -> np.ndarray:
    valid = ~np.isnan(window)
    idx = window.shape[0] - 1 - np.argmax(valid[::-1], axis=0)
    last = window[idx, np.arange(window.shape[1])]
    return np.where(valid.any(axis=0), last, np.nan)


def window_features(window: np.ndarray) -> np.ndarray:
    """Features for the newest reading from a (T, n_sensors) window, newest last."""
    long_w = window[-LONG_WINDOW:]
    short_w = long_w[-SHORT_WINDOW:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean_s, std_s = np.nanmean(short_w, axis=0), np.nanstd(short_w, axis=0)
        mean_l = np.nanmean(long_w, axis=0)
    per_sensor = np.stack([_last_valid(long_w), mean_s, std_s, mean_l, mean_s - mean_l], axis=1)
    return np.append(per_sensor.ravel(), np.isnan(long_w).mean())


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorised equivalent of `window_features` for every row of `df`.

    `df` needs machine_id, timestamp and the sensor columns, sorted by time per machine.
    """
    gap = df.groupby("machine_id", sort=False)["timestamp"].diff().dt.total_seconds()
    segment = ((gap > GAP_RESET_SECONDS) | (gap <= 0)).groupby(df["machine_id"], sort=False).cumsum()

    parts = []
    for _, g in df.groupby([df["machine_id"], segment], sort=False):
        x = g[list(SENSORS)]
        short = x.rolling(SHORT_WINDOW, min_periods=1)
        mean_s, mean_l = short.mean(), x.rolling(LONG_WINDOW, min_periods=1).mean()
        cols: dict[str, pd.Series] = {}
        last = x.ffill(limit=LONG_WINDOW - 1)
        # pandas' online std leaves ~1e-6 residue when only one value is valid; numpy gives exactly 0
        std_s = short.std(ddof=0).mask(short.count() == 1, 0.0)
        for s in SENSORS:
            cols[f"{s}_last"], cols[f"{s}_mean_s"], cols[f"{s}_std_s"] = last[s], mean_s[s], std_s[s]
            cols[f"{s}_mean_l"], cols[f"{s}_delta"] = mean_l[s], mean_s[s] - mean_l[s]
        cols["missing_frac"] = x.isna().mean(axis=1).rolling(LONG_WINDOW, min_periods=1).mean()
        parts.append(pd.DataFrame(cols, index=g.index))
    return pd.concat(parts).loc[df.index, FEATURE_NAMES]
