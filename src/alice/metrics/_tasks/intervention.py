"""Exact five-view intervention robustness scoring."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

VIEW_NAMES = ("obs_cf", "obs_resample", "soft", "hard_matched", "hard_shifted")
from ..ranks import score_episode

from ..types import Episode, Prediction, PredictionRequest
from .common import find_summary

HEADLINE_KEYS = (
    ("obs_resample", "all", "rank_agreement"),
    ("soft", "all", "rank_agreement"),
    ("hard_matched", "all", "auroc_A_do"),
    ("hard_matched", "all", "rank_selectivity"),
    ("hard_matched", "all", "cut_edge_rank_decrease_auroc"),
    ("hard_shifted", "all", "auroc_A_do"),
    ("hard_shifted", "all", "rank_selectivity"),
    ("hard_shifted", "all", "cut_edge_rank_decrease_auroc"),
)


def _stratified(
    rows: list[dict[str, Any]], group_field: str | None
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, str, str, str], list[float | None]] = defaultdict(list)
    for row in rows:
        group = "overall" if group_field is None else row[group_field]
        grouped[(group, row["view"], row["slot_class"], row["metric"])].append(
            row["value"]
        )
    output = []
    for (group, view, slot_class, metric), values in sorted(
        grouped.items(), key=lambda item: str(item[0])
    ):
        defined = [float(value) for value in values if value is not None and np.isfinite(value)]
        output.append(
            {
                "group": group,
                "view": view,
                "slot_class": slot_class,
                "metric": metric,
                "mean": float(np.mean(defined)) if defined else None,
                "n_defined": len(defined),
                "n_total": len(values),
            }
        )
    return output


@dataclass
class InterventionTask:
    id: str = "intervention_robustness"
    version: str = "2"
    required_fields: frozenset[str] = frozenset({*VIEW_NAMES, "A", "A_do"})
    required_model_capabilities: frozenset[str] = frozenset({"full_matrix"})
    primary_metrics: tuple[str, ...] = tuple("/".join(key) for key in HEADLINE_KEYS)
    metric_directions: Mapping[str, str | None] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.metric_directions = defaultdict(
            lambda: None,
            {
                "rank_drift": "lower",
                "rank_collateral_drift": "lower",
                "auroc": "higher",
                "auroc_A_do": "higher",
                "auroc_unaffected_A": "higher",
                "delta_auroc": "higher",
                "rank_agreement": "higher",
                "cut_edge_rank_decrease": "higher",
                "rank_selectivity": "higher",
                "cut_edge_rank_decrease_auroc": "higher",
            },
        )

    def requests(self, episode: Episode) -> list[PredictionRequest]:
        return [
            PredictionRequest(episode.key, view, episode.arrays[view], int(episode.target_index))
            for view in VIEW_NAMES
        ]

    def score(self, episode: Episode, predictions: Mapping[str, Prediction]) -> list[dict[str, Any]]:
        rows = score_episode(
            {view: predictions[view].probabilities for view in VIEW_NAMES},
            episode.arrays["A"],
            episode.arrays["A_do"],
            int(episode.metadata["intervention_index"]),
            int(episode.target_index),
        )
        for row in rows:
            view = row["view"]
            row["mechanism_family"] = episode.metadata["mechanism_family"]
            row["intervention_is_target"] = episode.metadata["intervention_is_target"]
            row["intervention_strength"] = (
                episode.metadata["soft_strength"]
                if view == "soft"
                else episode.metadata["shift_strength"] if view == "hard_shifted" else 0.0
            )
            row["comparison_key"] = f"{view}/{row['slot_class']}/{row['metric']}"
            row["comparison_label"] = (
                f"{view.replace('_', ' ')} / {row['slot_class']} / {row['metric'].replace('_', ' ')}"
            )
            row["direction"] = self.metric_directions[row["metric"]]
        return rows

    def aggregate(self, rows: list[dict[str, Any]]) -> Mapping[str, Any]:
        by_view_slot = [
            {**row, "view_slot": f"{row['view']}/{row['slot_class']}"}
            for row in _stratified(rows, None)
        ]
        headline = []
        for view, slot, metric in HEADLINE_KEYS:
            group = f"{view}/{slot}"
            summary = find_summary(by_view_slot, metric, view_slot=group)
            if summary is None:
                continue
            headline.append(
                {
                    "key": f"{group}/{metric}",
                    "label": f"{view.replace('_', ' ')} / {slot} / {metric.replace('_', ' ')}",
                    "direction": self.metric_directions[metric],
                    **summary,
                }
            )
        return {
            "headline": headline,
            "groups": {
                "overall": _stratified(rows, None),
                "by_view": _stratified(rows, "view"),
                "by_slot_class": _stratified(rows, "slot_class"),
                "by_view_slot_class": by_view_slot,
                "by_mechanism_family": _stratified(rows, "mechanism_family"),
                "by_intervention_strength": _stratified(rows, "intervention_strength"),
                "by_intervention_is_target": _stratified(rows, "intervention_is_target"),
            },
        }


def intervention_task() -> InterventionTask:
    return InterventionTask()
