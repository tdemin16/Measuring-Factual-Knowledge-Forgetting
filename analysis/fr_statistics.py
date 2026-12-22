"""Shared helpers for forget-and-reappear trajectory analyses."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve_checkpoint_path(trend_path: Path, filename: str) -> Path:
    """Resolve the recorded checkpoint path or its copy beside the trend."""
    recorded = Path(filename)
    if not recorded.is_absolute():
        recorded = REPO_ROOT / recorded
    if recorded.is_file():
        return recorded

    adjacent = trend_path.parent / recorded.name
    if adjacent.is_file():
        return adjacent
    return recorded


def bracketed_zero_runs(success_counts: Sequence[int]) -> list[tuple[int, int]]:
    """Return maximal zero-count runs with a successful checkpoint on each side."""
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in success_counts):
        raise ValueError("success_counts must contain non-negative integers")
    runs: list[tuple[int, int]] = []
    index = 0
    while index < len(success_counts):
        if success_counts[index] != 0:
            index += 1
            continue
        start = index
        while index < len(success_counts) and success_counts[index] == 0:
            index += 1
        end = index - 1
        if start > 0 and end + 1 < len(success_counts):
            if success_counts[start - 1] > 0 and success_counts[end + 1] > 0:
                runs.append((start, end))
    return runs


def benjamini_hochberg(p_values: Iterable[float]) -> list[float]:
    """Return Benjamini--Hochberg adjusted p-values in input order."""
    values = np.asarray(list(p_values), dtype=float)
    if values.ndim != 1 or np.any(~np.isfinite(values)) or np.any(
        (values < 0.0) | (values > 1.0)
    ):
        raise ValueError("p-values must be finite values in [0, 1]")
    if values.size == 0:
        return []
    order = np.argsort(values)
    ranked = values[order] * values.size / np.arange(1, values.size + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted = np.empty_like(ranked)
    adjusted[order] = np.minimum(ranked, 1.0)
    return adjusted.tolist()
