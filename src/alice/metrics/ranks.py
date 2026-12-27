"""Threshold-free metrics for the intervention robustness benchmark."""
from __future__ import annotations

from typing import Any

import numpy as np


def _average_ranks(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).ravel()
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(1, len(values) + 1, dtype=np.float64)
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts), dtype=np.float64)
    np.add.at(sums, inverse, ranks)
    return (sums / counts)[inverse]


def normalized_offdiag_ranks(scores: np.ndarray) -> np.ndarray:
    """Convert off-diagonal scores to tie-safe average ranks normalized to [0, 1]."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1]:
        raise ValueError("scores must be a square matrix")
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    offdiag = ~np.eye(len(scores), dtype=bool)
    ranked = np.zeros_like(scores, dtype=np.float64)
    count = int(offdiag.sum())
    if count:
        ranks = _average_ranks(scores[offdiag])
        ranked[offdiag] = (ranks - 1.0) / max(count - 1, 1)
    return ranked


def masked_rank_drift(
    reference: np.ndarray,
    changed: np.ndarray,
    mask: np.ndarray,
) -> float | None:
    """Mean rank drift after independently ranking scores within the selected mask."""
    reference = np.asarray(reference, dtype=np.float64)
    changed = np.asarray(changed, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if reference.shape != changed.shape or mask.shape != reference.shape:
        raise ValueError("reference, changed, and mask must have equal shapes")
    reference_values = reference[mask]
    changed_values = changed[mask]
    if not len(reference_values):
        return None
    if not np.isfinite(reference_values).all() or not np.isfinite(changed_values).all():
        raise ValueError("masked scores must be finite")
    denominator = max(len(reference_values) - 1, 1)
    reference_ranks = (_average_ranks(reference_values) - 1.0) / denominator
    changed_ranks = (_average_ranks(changed_values) - 1.0) / denominator
    return float(np.mean(np.abs(reference_ranks - changed_ranks)))


def auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Tie-safe rank AUROC; return None when either class is absent."""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=np.uint8).ravel()
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have equal length")
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    positive = labels == 1
    n_positive = int(positive.sum())
    n_negative = len(labels) - n_positive
    if n_positive == 0 or n_negative == 0:
        return None
    ranks = _average_ranks(scores)
    value = (
        ranks[positive].sum() - n_positive * (n_positive + 1) / 2
    ) / (n_positive * n_negative)
    return float(value)


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    """Spearman rank correlation with average ties and safe constant handling."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if len(x) != len(y):
        raise ValueError("x and y must have equal length")
    if len(x) < 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        return None
    rx, ry = _average_ranks(x), _average_ranks(y)
    if np.ptp(rx) == 0 or np.ptp(ry) == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def probability_drift(
    reference: np.ndarray,
    changed: np.ndarray,
    mask: np.ndarray | None = None,
) -> float | None:
    """Mean absolute probability change on a selected set of adjacency slots."""
    reference = np.asarray(reference, dtype=np.float64)
    changed = np.asarray(changed, dtype=np.float64)
    if reference.shape != changed.shape:
        raise ValueError("probability matrices must have equal shape")
    if mask is None:
        mask = ~np.eye(reference.shape[0], dtype=bool)
    values = np.abs(reference - changed)[np.asarray(mask, dtype=bool)]
    return float(values.mean()) if len(values) else None


def slot_class_masks(d: int, target: int | None = None) -> dict[str, np.ndarray]:
    """Return disjoint off-diagonal masks based on the designated target."""
    target = d - 1 if target is None else int(target)
    offdiag = ~np.eye(d, dtype=bool)
    feature_to_target = np.zeros((d, d), dtype=bool)
    feature_to_target[:, target] = True
    feature_to_target[target, target] = False
    target_to_feature = np.zeros((d, d), dtype=bool)
    target_to_feature[target, :] = True
    target_to_feature[target, target] = False
    return {
        "feature->target": feature_to_target,
        "target->feature": target_to_feature,
        "feature->feature": offdiag & ~feature_to_target & ~target_to_feature,
    }


def _masked_auroc(probability: np.ndarray, adjacency: np.ndarray, mask: np.ndarray) -> float | None:
    return auroc(np.asarray(probability)[mask], np.asarray(adjacency)[mask])


def score_episode(
    probabilities: dict[str, np.ndarray],
    A: np.ndarray,
    A_do: np.ndarray,
    intervention_index: int,
    target_index: int | None = None,
    report_incident: bool = False,
) -> list[dict[str, Any]]:
    """Return tidy per-view/per-slot-class metrics for one intervention episode."""
    A = np.asarray(A, dtype=np.uint8)
    A_do = np.asarray(A_do, dtype=np.uint8)
    d = len(A)
    target_index = d - 1 if target_index is None else int(target_index)
    if A.shape != (d, d) or A_do.shape != A.shape:
        raise ValueError("adjacencies must be equal square matrices")
    expected = A.copy()
    expected[:, intervention_index] = 0
    if not np.array_equal(A_do, expected):
        raise ValueError("A_do must equal A with exactly incoming intervention edges removed")
    for view in ("obs_cf", "obs_resample", "soft", "hard_matched", "hard_shifted"):
        if view not in probabilities or np.asarray(probabilities[view]).shape != A.shape:
            raise ValueError(f"missing or malformed probabilities for {view}")

    offdiag = ~np.eye(d, dtype=bool)
    cut = (A == 1) & (A_do == 0)
    unaffected = offdiag & ~cut
    incident = np.zeros((d, d), dtype=bool)
    incident[intervention_index, :] = True
    incident[:, intervention_index] = True
    incident &= offdiag
    p_obs = np.asarray(probabilities["obs_cf"], dtype=np.float64)
    r_obs = normalized_offdiag_ranks(p_obs)
    classes = {"all": offdiag, **slot_class_masks(d, target_index)}
    rows: list[dict[str, Any]] = []

    def add(view: str, slot_class: str, metric: str, value: float | None) -> None:
        rows.append(
            {
                "view": view,
                "slot_class": slot_class,
                "metric": metric,
                "value": value,
            }
        )

    baseline_auc = _masked_auroc(p_obs, A, offdiag)
    add("obs_cf", "all", "auroc", baseline_auc)
    for view in ("obs_resample", "soft"):
        p_view = np.asarray(probabilities[view], dtype=np.float64)
        for name, class_mask in classes.items():
            mask = offdiag & class_mask
            view_auc = _masked_auroc(p_view, A, mask)
            reference_auc = _masked_auroc(p_obs, A, mask)
            add(view, name, "probability_drift", probability_drift(p_obs, p_view, mask))
            add(view, name, "rank_drift", masked_rank_drift(p_obs, p_view, mask))
            add(view, name, "rank_agreement", safe_spearman(p_obs[mask], p_view[mask]))
            add(
                view,
                name,
                "delta_auroc",
                None if view_auc is None or reference_auc is None else view_auc - reference_auc,
            )

    for view in ("hard_matched", "hard_shifted"):
        p_view = np.asarray(probabilities[view], dtype=np.float64)
        r_view = normalized_offdiag_ranks(p_view)
        add(view, "all", "auroc_A_do", _masked_auroc(p_view, A_do, offdiag))
        cut_response = (
            float(np.mean(p_obs[cut] - p_view[cut])) if np.any(cut) else None
        )
        collateral = probability_drift(p_obs, p_view, unaffected)
        cut_rank_response = (
            float(np.mean(r_obs[cut] - r_view[cut])) if np.any(cut) else None
        )
        rank_collateral = masked_rank_drift(p_obs, p_view, unaffected)
        add(view, "all", "auroc_unaffected_A", _masked_auroc(p_view, A, unaffected))
        add(view, "all", "cut_edge_probability_decrease", cut_response)
        add(view, "all", "collateral_drift", collateral)
        add(
            view,
            "all",
            "selectivity",
            None if cut_response is None or collateral is None else cut_response - collateral,
        )
        add(view, "all", "cut_edge_rank_decrease", cut_rank_response)
        add(view, "all", "rank_collateral_drift", rank_collateral)
        add(
            view,
            "all",
            "rank_selectivity",
            None
            if cut_rank_response is None or rank_collateral is None
            else cut_rank_response - rank_collateral,
        )
        add(
            view,
            "all",
            "cut_edge_rank_decrease_auroc",
            auroc(r_obs[offdiag] - r_view[offdiag], cut[offdiag]),
        )
        for name, class_mask in slot_class_masks(d, target_index).items():
            unaffected_class = unaffected & class_mask
            cut_class = cut & class_mask
            class_cut_rank_response = (
                float(np.mean(r_obs[cut_class] - r_view[cut_class]))
                if np.any(cut_class)
                else None
            )
            class_rank_collateral = masked_rank_drift(
                p_obs, p_view, unaffected_class
            )
            add(view, name, "auroc_unaffected_A", _masked_auroc(p_view, A, unaffected_class))
            add(view, name, "collateral_drift", probability_drift(p_obs, p_view, unaffected_class))
            add(
                view,
                name,
                "cut_edge_probability_decrease",
                float(np.mean(p_obs[cut_class] - p_view[cut_class]))
                if np.any(cut_class)
                else None,
            )
            add(view, name, "cut_edge_rank_decrease", class_cut_rank_response)
            add(view, name, "rank_collateral_drift", class_rank_collateral)
            add(
                view,
                name,
                "rank_selectivity",
                None
                if class_cut_rank_response is None or class_rank_collateral is None
                else class_cut_rank_response - class_rank_collateral,
            )
        if report_incident:
            incident_unaffected = incident & unaffected
            add(
                view,
                "incident_unaffected",
                "collateral_drift",
                probability_drift(p_obs, p_view, incident_unaffected),
            )
    return rows


def mean_optional(values: list[float | None]) -> float | None:
    finite = [float(value) for value in values if value is not None and np.isfinite(value)]
    return float(np.mean(finite)) if finite else None
