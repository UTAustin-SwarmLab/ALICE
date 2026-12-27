"""Paper metrics, including paired-view alignment and intervention scoring."""
import numpy as np
from .ranks import auroc
from .types import Episode, Prediction, PredictionRequest
from ._tasks.common import summarize
from ._tasks.invariance import InvarianceTask
from ._tasks.intervention import InterventionTask
from ._tasks.width_invariance import (WidthNoiseInvarianceTask, WidthStructuredInvarianceTask,
                                     ColumnDuplicationInvarianceTask, StructuralTwinInvarianceTask)

def graph_metrics(scores, adjacency, truth):
    """Directed off-diagonal metrics; ordered SHD counts a reversal twice."""
    scores = np.asarray(scores)
    truth = np.asarray(truth, dtype=bool)
    adjacency = np.asarray(adjacency, dtype=bool)
    if scores.shape != truth.shape or adjacency.shape != truth.shape or truth.ndim != 2 or truth.shape[0] != truth.shape[1]:
        raise ValueError("scores, adjacency and truth must have the same square shape")
    mask = ~np.eye(len(truth), dtype=bool)
    tp = np.count_nonzero(adjacency[mask] & truth[mask])
    precision = float(tp / max(1, np.count_nonzero(adjacency[mask])))
    recall = float(tp / max(1, np.count_nonzero(truth[mask])))
    orientation = []
    for i in range(len(truth)):
        for j in range(i+1, len(truth)):
            if truth[i,j] != truth[j,i]:
                orientation.append(0.5 if scores[i,j] == scores[j,i] else float((scores[i,j] > scores[j,i]) == truth[i,j]))
    return {"edge_auroc": auroc(scores[mask], truth[mask]), "precision": precision,
            "recall": recall, "f1": 2*precision*recall/(precision+recall) if precision+recall else 0.,
            "ordered_shd": float(np.count_nonzero(adjacency[mask] != truth[mask])),
            "orientation": float(np.mean(orientation)) if orientation else None}

class GraphRecoveryTask:
    def requests(self, episode):
        return [PredictionRequest(episode.key, "table", episode.arrays["table"], episode.target_index)]

    def score(self, episode, predictions, *, adjacency):
        values = graph_metrics(predictions["table"].probabilities, adjacency, episode.arrays["A"])
        return [{**episode.metadata, "metric": k, "value": v} for k,v in values.items()]

    def aggregate(self, rows):
        return {"headline": summarize(rows, "group", lambda _: "overall"),
                "groups": {"by_family": summarize(rows, "family", lambda r:r.get("family", "unknown")),
                           "by_width": summarize(rows, "d", lambda r:r.get("d", 0))}}

_TASKS = {"graph_recovery": GraphRecoveryTask, "invariance": InvarianceTask,
          "width_noise_invariance": WidthNoiseInvarianceTask,
          "width_structured_invariance": WidthStructuredInvarianceTask,
          "column_duplication_invariance": ColumnDuplicationInvarianceTask,
          "structural_twin_invariance": StructuralTwinInvarianceTask,
          "intervention_robustness": InterventionTask}

def get_task(name):
    """Return requests, score, and aggregate methods for a benchmark task."""
    if name not in _TASKS:
        raise ValueError(f"unknown metric task {name!r}")
    return _TASKS[name]()
