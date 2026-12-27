from dataclasses import dataclass, field
from typing import Any
import numpy as np

@dataclass
class Episode:
    """Frozen episode. Arrays are stored separately from JSON metadata."""

    key: str
    arrays: dict[str, np.ndarray]
    metadata: dict[str, Any] = field(default_factory=dict)
    target_index: int | None = None

@dataclass(frozen=True)
class PredictionRequest:
    """One canonical table request produced by a task.

    ``mode`` selects how a model should read ``table``. The default ``"tabular"``
    treats it as an i.i.d. design matrix (every existing task). ``"time_series"``
    marks it as a contiguous multivariate series whose rows are ordered in time;
    a temporal model may build lags from it, while a plain tabular baseline is
    free to ignore the distinction and read the same array as a table.
    """

    episode_key: str
    request_key: str
    table: np.ndarray
    target_index: int
    mode: str = "tabular"

@dataclass
class Prediction:
    """Canonical directed prediction in probability space."""

    probabilities: np.ndarray
    logits: np.ndarray | None = None

    def validated(self, width: int) -> "Prediction":
        probabilities = np.asarray(self.probabilities, dtype=np.float32).copy()
        if probabilities.shape != (width, width) or not np.isfinite(probabilities).all():
            raise ValueError(f"probabilities must be finite with shape {(width, width)}")
        if np.any((probabilities < 0) | (probabilities > 1)):
            raise ValueError("probabilities must lie in [0, 1]")
        np.fill_diagonal(probabilities, 0.0)
        logits = None
        if self.logits is not None:
            logits = np.asarray(self.logits, dtype=np.float32).copy()
            if logits.shape != (width, width) or not np.isfinite(logits).all():
                raise ValueError(f"logits must be finite with shape {(width, width)}")
            np.fill_diagonal(logits, 0.0)
        return Prediction(probabilities, logits)
