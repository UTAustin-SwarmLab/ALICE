"""The fitted paper decoder: adaptive threshold and reciprocal-edge resolution."""
from typing import Any, Mapping
import numpy as np
CONFLICT_POLICY = "keep_stronger_direction"

def score_features(scores: np.ndarray) -> np.ndarray:
    """Permutation-invariant features available without graph labels."""
    scores = np.asarray(scores, dtype=np.float64)
    width = len(scores)
    offdiag = ~np.eye(width, dtype=bool)
    values = scores[offdiag]
    quantiles = np.quantile(values, [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
    pair_max = []
    direction_gap = []
    for left in range(width):
        for right in range(left + 1, width):
            forward = scores[left, right]
            reverse = scores[right, left]
            pair_max.append(max(forward, reverse))
            direction_gap.append(abs(forward - reverse))
    return np.asarray(
        [
            1.0,
            np.log(float(width)),
            values.mean(),
            values.std(),
            *quantiles,
            np.mean(values > 0.50),
            np.mean(values > 0.75),
            np.mean(values > 0.90),
            np.mean(pair_max),
            np.mean(direction_gap),
        ],
        dtype=np.float64,
    )

def decode_graph(
    scores: np.ndarray, threshold: float, conflict_policy: str = CONFLICT_POLICY
) -> np.ndarray:
    """Threshold scores and deterministically remove two-cycles."""
    scores = np.asarray(scores, dtype=np.float64)
    predicted = scores > float(threshold)
    np.fill_diagonal(predicted, False)
    if conflict_policy != CONFLICT_POLICY:
        raise ValueError(f"unsupported conflict policy {conflict_policy!r}")
    for left in range(len(scores)):
        for right in range(left + 1, len(scores)):
            if predicted[left, right] and predicted[right, left]:
                if scores[left, right] >= scores[right, left]:
                    predicted[right, left] = False
                else:
                    predicted[left, right] = False
    return predicted.astype(np.uint8)

def predict_threshold(calibrator: Mapping[str, Any], scores: np.ndarray) -> float:
    selected = calibrator.get("selected", "global")
    if selected == "global":
        return float(calibrator["global_threshold"])
    features = score_features(scores)
    mean = np.asarray(calibrator["adaptive"]["feature_mean"], dtype=np.float64)
    scale = np.asarray(calibrator["adaptive"]["feature_scale"], dtype=np.float64)
    coefficients = np.asarray(calibrator["adaptive"]["coefficients"], dtype=np.float64)
    standardized = (features - mean) / scale
    logit_threshold = float(standardized @ coefficients)
    threshold = 1.0 / (1.0 + np.exp(-np.clip(logit_threshold, -20.0, 20.0)))
    low, high = calibrator["threshold_clip"]
    return float(np.clip(threshold, low, high))
