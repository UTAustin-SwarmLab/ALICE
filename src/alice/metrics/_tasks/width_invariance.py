"""Rank-based width invariance for noise and structured added components."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from ..ranks import auroc, masked_rank_drift, safe_spearman

from ..types import Episode, Prediction, PredictionRequest
from .common import summarize


_DIRECTIONS = {
    "consistency": "higher",
    "view_auroc": "higher",
    "rank_drift": "lower",
    "clean_auroc": "higher",
    "wide_auroc": "higher",
    "auroc_delta": None,
}

def _component_values(clean: np.ndarray, wide: np.ndarray, adjacency: np.ndarray) -> dict[str, float | None]:
    offdiag = ~np.eye(len(adjacency), dtype=bool)
    clean_scores = np.asarray(clean, dtype=np.float64)
    wide_scores = np.asarray(wide, dtype=np.float64)
    clean_auc = auroc(clean_scores[offdiag], adjacency[offdiag])
    wide_auc = auroc(wide_scores[offdiag], adjacency[offdiag])
    return {
        "consistency": safe_spearman(clean_scores[offdiag], wide_scores[offdiag]),
        "view_auroc": (
            float(np.mean([clean_auc, wide_auc]))
            if clean_auc is not None and wide_auc is not None
            else clean_auc if wide_auc is None else wide_auc
        ),
        "rank_drift": masked_rank_drift(clean_scores, wide_scores, offdiag),
        "clean_auroc": clean_auc,
        "wide_auroc": wide_auc,
        "auroc_delta": None if clean_auc is None or wide_auc is None else wide_auc - clean_auc,
    }

def _rows(values: Mapping[str, float | None], metadata: Mapping[str, Any], component: str) -> list[dict[str, Any]]:
    return [
        {
            "metric": metric,
            "value": value,
            "comparison_key": metric,
            "comparison_label": metric.replace("_", " "),
            "direction": _DIRECTIONS[metric],
            "component": component,
            **metadata,
        }
        for metric, value in values.items()
    ]

def _aggregate(rows: list[dict[str, Any]]) -> Mapping[str, Any]:
    overall = summarize(rows, "group", lambda _: "overall")
    headline = [
        {
            "key": row["metric"],
            "label": row["metric"].replace("_", " "),
            "direction": _DIRECTIONS[row["metric"]],
            **row,
        }
        for row in overall
        if row["metric"] in {"consistency", "view_auroc", "rank_drift"}
    ]
    return {
        "headline": headline,
        "groups": {
            "overall": overall,
            "by_component": summarize(rows, "component", lambda row: row["component"]),
            "by_wide_nodes": summarize(rows, "wide_nodes", lambda row: row["wide_nodes"]),
        },
    }


@dataclass
class WidthNoiseInvarianceTask:
    id: str = "width_noise_invariance"
    version: str = "2"
    required_fields: frozenset[str] = frozenset(
        {"clean", "wide", "A_clean", "A_wide", "clean_to_wide"}
    )
    required_model_capabilities: frozenset[str] = frozenset({"full_matrix"})
    primary_metrics: tuple[str, ...] = ("consistency", "view_auroc", "rank_drift")
    metric_directions: Mapping[str, str | None] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.metric_directions = dict(_DIRECTIONS)

    def requests(self, episode: Episode) -> list[PredictionRequest]:
        return [
            PredictionRequest(episode.key, "clean", episode.arrays["clean"], int(episode.metadata["target_clean"])),
            PredictionRequest(episode.key, "wide", episode.arrays["wide"], int(episode.metadata["target_wide"])),
        ]

    def score(self, episode: Episode, predictions: Mapping[str, Prediction]) -> list[dict[str, Any]]:
        mapping = np.asarray(episode.arrays["clean_to_wide"], dtype=np.int64)
        wide = predictions["wide"].probabilities[np.ix_(mapping, mapping)]
        values = _component_values(predictions["clean"].probabilities, wide, episode.arrays["A_clean"])
        return _rows(values, episode.metadata, "original")

    def aggregate(self, rows: list[dict[str, Any]]) -> Mapping[str, Any]:
        return _aggregate(rows)


@dataclass
class WidthStructuredInvarianceTask:
    id: str = "width_structured_invariance"
    version: str = "2"
    required_fields: frozenset[str] = frozenset(
        {"clean_a", "clean_b", "wide", "A_a", "A_b", "A_wide", "a_to_wide", "b_to_wide"}
    )
    required_model_capabilities: frozenset[str] = frozenset({"full_matrix"})
    primary_metrics: tuple[str, ...] = ("consistency", "view_auroc", "rank_drift")
    metric_directions: Mapping[str, str | None] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.metric_directions = dict(_DIRECTIONS)

    def requests(self, episode: Episode) -> list[PredictionRequest]:
        return [
            PredictionRequest(episode.key, "clean_a", episode.arrays["clean_a"], int(episode.metadata["target_a"])),
            PredictionRequest(episode.key, "clean_b", episode.arrays["clean_b"], int(episode.metadata["target_b"])),
            PredictionRequest(episode.key, "wide", episode.arrays["wide"], int(episode.metadata["target_wide"])),
        ]

    def score(self, episode: Episode, predictions: Mapping[str, Prediction]) -> list[dict[str, Any]]:
        rows = []
        for component in ("a", "b"):
            mapping = np.asarray(episode.arrays[f"{component}_to_wide"], dtype=np.int64)
            wide = predictions["wide"].probabilities[np.ix_(mapping, mapping)]
            values = _component_values(
                predictions[f"clean_{component}"].probabilities,
                wide,
                episode.arrays[f"A_{component}"],
            )
            rows.extend(_rows(values, episode.metadata, component))
        return rows

    def aggregate(self, rows: list[dict[str, Any]]) -> Mapping[str, Any]:
        return _aggregate(rows)

def width_noise_invariance_task() -> WidthNoiseInvarianceTask:
    return WidthNoiseInvarianceTask()

def width_structured_invariance_task() -> WidthStructuredInvarianceTask:
    return WidthStructuredInvarianceTask()


_DUPLICATION_DIRECTIONS = {
    "projection_consistency": "higher",
    "view_auroc": "higher",
    "clean_auroc": "higher",
    "keep_original_auroc": "higher",
    "keep_duplicate_auroc": "higher",
    "twin_edge_max_probability": "lower",
}

def _duplication_projections(
    matrix: np.ndarray, mapping: np.ndarray, duplicated_clean_index: int, duplicate_position: int
) -> tuple[np.ndarray, np.ndarray]:
    keep_original = np.asarray(matrix)[np.ix_(mapping, mapping)]
    replacement = np.asarray(mapping, dtype=np.int64).copy()
    replacement[duplicated_clean_index] = duplicate_position
    keep_duplicate = np.asarray(matrix)[np.ix_(replacement, replacement)]
    return keep_original, keep_duplicate


@dataclass
class ColumnDuplicationInvarianceTask:
    id: str = "column_duplication_invariance"
    version: str = "1"
    required_fields: frozenset[str] = frozenset(
        {"clean", "duplicated", "A_clean", "A_duplicated", "clean_to_duplicated"}
    )
    required_model_capabilities: frozenset[str] = frozenset({"full_matrix"})
    primary_metrics: tuple[str, ...] = ("projection_consistency", "view_auroc")
    metric_directions: Mapping[str, str | None] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.metric_directions = dict(_DUPLICATION_DIRECTIONS)

    def requests(self, episode: Episode) -> list[PredictionRequest]:
        return [
            PredictionRequest(
                episode.key,
                "clean",
                episode.arrays["clean"],
                int(episode.metadata["target_clean"]),
            ),
            PredictionRequest(
                episode.key,
                "duplicated",
                episode.arrays["duplicated"],
                int(episode.metadata["target_duplicated"]),
            ),
        ]

    def score(self, episode: Episode, predictions: Mapping[str, Prediction]) -> list[dict[str, Any]]:
        clean = np.asarray(predictions["clean"].probabilities, dtype=np.float64)
        duplicated = np.asarray(predictions["duplicated"].probabilities, dtype=np.float64)
        truth = np.asarray(episode.arrays["A_clean"], dtype=np.uint8)
        mapping = np.asarray(episode.arrays["clean_to_duplicated"], dtype=np.int64)
        duplicated_clean_index = int(episode.metadata["duplicated_clean_index"])
        duplicate_position = int(episode.metadata["duplicate_position"])
        keep_original, keep_duplicate = _duplication_projections(
            duplicated, mapping, duplicated_clean_index, duplicate_position
        )
        offdiag = ~np.eye(len(truth), dtype=bool)
        aucs = [
            auroc(clean[offdiag], truth[offdiag]),
            auroc(keep_original[offdiag], truth[offdiag]),
            auroc(keep_duplicate[offdiag], truth[offdiag]),
        ]
        defined_aucs = [value for value in aucs if value is not None]
        values = {
            "projection_consistency": safe_spearman(
                keep_original[offdiag], keep_duplicate[offdiag]
            ),
            "view_auroc": float(np.mean(defined_aucs)) if defined_aucs else None,
            "clean_auroc": aucs[0],
            "keep_original_auroc": aucs[1],
            "keep_duplicate_auroc": aucs[2],
            "twin_edge_max_probability": float(
                max(
                    duplicated[int(episode.metadata["original_position"]), duplicate_position],
                    duplicated[duplicate_position, int(episode.metadata["original_position"])],
                )
            ),
        }
        return [
            {
                "metric": metric,
                "value": value,
                "comparison_key": metric,
                "comparison_label": metric.replace("_", " "),
                "direction": _DUPLICATION_DIRECTIONS[metric],
                **episode.metadata,
            }
            for metric, value in values.items()
        ]

    def aggregate(self, rows: list[dict[str, Any]]) -> Mapping[str, Any]:
        overall = summarize(rows, "group", lambda _: "overall")
        headline = [
            {
                "key": row["metric"],
                "label": row["metric"].replace("_", " "),
                "direction": _DUPLICATION_DIRECTIONS[row["metric"]],
                **row,
            }
            for row in overall
            if row["metric"] in self.primary_metrics
        ]
        return {
            "headline": headline,
            "groups": {
                "overall": overall,
                "by_duplicated_role": summarize(
                    rows, "duplicated_role", lambda row: row["duplicated_role"]
                ),
                "by_nodes": summarize(rows, "n_nodes", lambda row: row["n_nodes"]),
            },
        }

def column_duplication_invariance_task() -> ColumnDuplicationInvarianceTask:
    return ColumnDuplicationInvarianceTask()



_STRUCTURAL_TWIN_DIRECTIONS = {
    "incident_twin_rank_consistency": "higher",
    "full_table_auroc": "higher",
}


@dataclass
class StructuralTwinInvarianceTask:
    id: str = "structural_twin_invariance"
    version: str = "1"
    required_fields: frozenset[str] = frozenset({"table", "A"})
    required_model_capabilities: frozenset[str] = frozenset({"full_matrix"})
    primary_metrics: tuple[str, ...] = (
        "incident_twin_rank_consistency",
        "full_table_auroc",
    )
    metric_directions: Mapping[str, str | None] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.metric_directions = dict(_STRUCTURAL_TWIN_DIRECTIONS)

    def requests(self, episode: Episode) -> list[PredictionRequest]:
        return [
            PredictionRequest(
                episode.key,
                "full",
                episode.arrays["table"],
                int(episode.metadata["target"]),
            )
        ]

    def score(self, episode: Episode, predictions: Mapping[str, Prediction]) -> list[dict[str, Any]]:
        scores = np.asarray(predictions["full"].probabilities, dtype=np.float64)
        truth = np.asarray(episode.arrays["A"], dtype=np.uint8)
        twin_a = int(episode.metadata["twin_a"])
        twin_b = int(episode.metadata["twin_b"])
        others = np.asarray(
            [node for node in range(len(scores)) if node not in (twin_a, twin_b)],
            dtype=np.int64,
        )
        incident_consistencies = [
            safe_spearman(scores[others, twin_a], scores[others, twin_b]),
            safe_spearman(scores[twin_a, others], scores[twin_b, others]),
        ]
        defined = [value for value in incident_consistencies if value is not None]
        offdiag = ~np.eye(len(truth), dtype=bool)
        values = {
            "incident_twin_rank_consistency": float(np.mean(defined)) if defined else None,
            "full_table_auroc": auroc(scores[offdiag], truth[offdiag]),
        }
        return [
            {
                "metric": metric,
                "value": value,
                "comparison_key": metric,
                "comparison_label": metric.replace("_", " "),
                "direction": _STRUCTURAL_TWIN_DIRECTIONS[metric],
                **episode.metadata,
            }
            for metric, value in values.items()
        ]

    def aggregate(self, rows: list[dict[str, Any]]) -> Mapping[str, Any]:
        overall = summarize(rows, "group", lambda _: "overall")
        headline = [
            {
                "key": row["metric"],
                "label": row["metric"].replace("_", " "),
                "direction": _STRUCTURAL_TWIN_DIRECTIONS[row["metric"]],
                **row,
            }
            for row in overall
        ]
        return {
            "headline": headline,
            "groups": {
                "overall": overall,
                "by_twin_role": summarize(rows, "twin_role", lambda row: row["twin_role"]),
                "by_nodes": summarize(rows, "n_nodes", lambda row: row["n_nodes"]),
                "by_topology": summarize(rows, "topology", lambda row: row["topology"]),
                "by_mechanism": summarize(rows, "mechanism", lambda row: row["mechanism"]),
            },
        }

def structural_twin_invariance_task() -> StructuralTwinInvarianceTask:
    return StructuralTwinInvarianceTask()
