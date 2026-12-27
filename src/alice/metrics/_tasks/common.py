"""Shared aggregation helpers for task plugins."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable

import numpy as np


def summarize(
    rows: list[dict[str, Any]],
    group_name: str,
    group_key: Callable[[dict[str, Any]], Any],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, str], list[float | None]] = defaultdict(list)
    for row in rows:
        if row.get("metric") == "probe_score":
            continue
        grouped[(group_key(row), row["metric"])].append(row.get("value"))
    output = []
    for (group, metric), values in sorted(grouped.items(), key=lambda item: str(item[0])):
        defined = [float(value) for value in values if value is not None and np.isfinite(value)]
        output.append(
            {
                group_name: group,
                "metric": metric,
                "mean": float(np.mean(defined)) if defined else None,
                "n_defined": len(defined),
                "n_total": len(values),
            }
        )
    return output


def find_summary(
    rows: list[dict[str, Any]], metric: str, **groups: Any
) -> dict[str, Any] | None:
    for row in rows:
        if row["metric"] == metric and all(row.get(key) == value for key, value in groups.items()):
            return row
    return None
