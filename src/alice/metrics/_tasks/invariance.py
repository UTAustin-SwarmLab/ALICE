"""Paired-view invariance: consistency between two views of the same DAG.

For each episode the model predicts an edge-score matrix on each of the two
views. We report:

* ``consistency`` - Spearman rank agreement between the two views' off-diagonal
  scores (an invariant model ranks edges the same way regardless of the draw).
* ``view_auroc``  - each view's AUROC against the shared ground truth, averaged,
  so a model cannot win by being invariantly wrong.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from ..ranks import auroc, safe_spearman

from ..types import Episode, Prediction, PredictionRequest
from .common import summarize

_VIEWS = ("view_a", "view_b")


@dataclass
class InvarianceTask:
    id: str = "invariance"
    version: str = "1"
    required_fields: frozenset[str] = frozenset({"view_a", "view_b", "A"})
    required_model_capabilities: frozenset[str] = frozenset({"full_matrix"})
    primary_metrics: tuple[str, ...] = ("consistency", "view_auroc")
    metric_directions: Mapping[str, str | None] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.metric_directions = {"consistency": "higher", "view_auroc": "higher"}

    def requests(self, episode: Episode) -> list[PredictionRequest]:
        mode = episode.metadata.get("mode", "tabular")
        return [
            PredictionRequest(episode.key, view, episode.arrays[view], int(episode.target_index), mode)
            for view in _VIEWS
        ]

    def score(self, episode: Episode, predictions: Mapping[str, Prediction]) -> list[dict[str, Any]]:
        adjacency = np.asarray(episode.arrays["A"], dtype=np.uint8)
        offdiag = ~np.eye(len(adjacency), dtype=bool)
        prob_a = predictions["view_a"].probabilities[offdiag]
        prob_b = predictions["view_b"].probabilities[offdiag]
        truth = adjacency[offdiag]
        aurocs = [value for value in (auroc(prob_a, truth), auroc(prob_b, truth)) if value is not None]
        values = {
            "consistency": safe_spearman(prob_a, prob_b),
            "view_auroc": float(np.mean(aurocs)) if aurocs else None,
        }
        rows = []
        for metric, value in values.items():
            rows.append(
                {
                    "metric": metric,
                    "value": value,
                    "comparison_key": metric,
                    "comparison_label": metric.replace("_", " "),
                    "direction": self.metric_directions[metric],
                    **episode.metadata,
                }
            )
        return rows

    def aggregate(self, rows: list[dict[str, Any]]) -> Mapping[str, Any]:
        overall = summarize(rows, "group", lambda _: "overall")
        headline = [
            {
                "key": row["metric"],
                "label": row["metric"].replace("_", " "),
                "direction": self.metric_directions[row["metric"]],
                **row,
            }
            for row in overall
        ]
        return {
            "headline": headline,
            "groups": {
                "overall": overall,
                "by_n_nodes": summarize(rows, "n_nodes", lambda row: row.get("n_nodes", 0)),
            },
        }


def invariance_task() -> InvarianceTask:
    return InvarianceTask()
