"""Shared time-series pre/post-processing for every model in v2 (CausalRivers and any other
contiguous multivariate series).

A time series is turned into a table, the model scores the table like any other, and the token
matrix is reduced back to a station matrix. The same three steps are used by our model and by
every tabular baseline, so all learned methods see identical inputs:

    lag_table(series, design)            pre:  lags 0..k per station, row stride, row cap
    <model>(table)  -> token scores      (T x T, T = n_stations * (k + 1))
    station_reduce(scores, colmap, n)    post: S[c, m] = max over c's lag>=1 tokens into m's lag-0

The reduction is applied in whatever score space the model returns (probabilities or logits);
max commutes with the sigmoid, so either gives the same ranking. Methods that model lags
themselves (VAR) take the raw series and do not use this module.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np

LAG_KEYS = ("timeseries_lag_k", "timeseries_stride", "timeseries_rows")
DEFAULT_LAG_K, DEFAULT_STRIDE, DEFAULT_ROWS = 3, 4, 1024


@dataclass(frozen=True)
class LagDesign:
    k: int = DEFAULT_LAG_K           # lags 0..k per station
    stride: int = DEFAULT_STRIDE     # keep every stride-th row after lagging
    rows: int = DEFAULT_ROWS         # then keep the first `rows` rows (0 = no cap)

    def __post_init__(self) -> None:
        if self.k < 1 or self.stride < 1 or self.rows < 0:
            raise ValueError(f"invalid lag design {self}")

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "LagDesign":
        return cls(int(config.get("timeseries_lag_k", DEFAULT_LAG_K)),
                   int(config.get("timeseries_stride", DEFAULT_STRIDE)),
                   int(config.get("timeseries_rows", DEFAULT_ROWS)))

    def provenance(self) -> dict[str, Any]:
        return {"lag_k": self.k, "stride": self.stride, "rows": self.rows,
                "row_selection": "lag_then_stride_then_first_rows",
                "reduction": "max_over_cause_lag>=1_into_effect_lag0"}


def lag_table(series: np.ndarray, design: LagDesign) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """(rows, n * (k + 1)) float32 table and its column map [(station, lag), ...], station-major.
    Lag columns are the series shifted forward, padded with the first value."""
    values = np.asarray(series, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("series must be (time, stations)")
    columns, colmap = [], []
    for station in range(values.shape[1]):
        for lag in range(design.k + 1):
            columns.append(np.concatenate([np.full(lag, values[0, station], dtype=values.dtype),
                                           values[:-lag, station]]) if lag else values[:, station])
            colmap.append((station, lag))
    table = np.column_stack(columns)[::design.stride]
    if design.rows and len(table) > design.rows:
        table = table[:design.rows]
    return np.ascontiguousarray(table, dtype=np.float32), colmap


def station_reduce(scores: np.ndarray, colmap: list[tuple[int, int]], n: int) -> np.ndarray:
    """Token scores (T x T, rows = cause token, cols = effect token) -> station scores (n x n):
    S[c, m] = max over c's lag>=1 tokens into m's lag-0 token; zero diagonal."""
    scores = np.asarray(scores, dtype=np.float32)
    lag0 = {station: i for i, (station, lag) in enumerate(colmap) if lag == 0}
    past = {s: [i for i, (station, lag) in enumerate(colmap) if station == s and lag >= 1] for s in range(n)}
    out = np.zeros((n, n), dtype=np.float32)
    for cause in range(n):
        for effect in range(n):
            if cause != effect and past[cause] and effect in lag0:
                out[cause, effect] = float(np.max(scores[past[cause], lag0[effect]]))
    return out


def lag_predict(series: np.ndarray, design: LagDesign,
                predict_tokens: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """One pass: lag table -> model (full token matrix, no privileged column) -> station matrix."""
    table, colmap = lag_table(series, design)
    tokens = np.asarray(predict_tokens(table))
    width = len(colmap)
    return station_reduce(tokens[:width, :width], colmap, np.asarray(series).shape[1])


def lag_predict_target(series: np.ndarray, design: LagDesign, target: int,
                       predict_tokens_target: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> np.ndarray:
    """Target-aware single pass: station `target`'s lag-0 column is the target (last token), every
    other lag column is a feature; the returned token matrix is reduced with the same rule."""
    table, colmap = lag_table(series, design)
    n = np.asarray(series).shape[1]
    target_col = colmap.index((int(target), 0))
    feature_cols = [i for i in range(len(colmap)) if i != target_col]
    tokens = np.asarray(predict_tokens_target(table[:, feature_cols], table[:, target_col]))
    order = [colmap[i] for i in feature_cols] + [colmap[target_col]]
    return station_reduce(tokens[:len(order), :len(order)], order, n)


def lag_predict_rotation(series: np.ndarray, design: LagDesign,
                         predict_tokens_target: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> np.ndarray:
    """Target-aware rotation: one target-aware pass per station, averaged."""
    n = np.asarray(series).shape[1]
    total = sum(lag_predict_target(series, design, m, predict_tokens_target).astype(np.float64) for m in range(n))
    return (total / n).astype(np.float32)


def probabilities_to_logits(probabilities: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).astype(np.float32)


def logits_to_probabilities(logits: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(np.asarray(logits, dtype=np.float64), -80, 80)))).astype(np.float32)
