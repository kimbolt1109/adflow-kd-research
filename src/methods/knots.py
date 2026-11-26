"""Optimal depth-knot partitioning via exact 1D Dynamic Programming (Theorem 2)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _to_positive_array(actions: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(actions, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"actions must be a non-empty 1D sequence, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("actions contains non-finite values")
    return np.maximum(arr, 1e-12)


def solve_optimal_knots(actions: Sequence[float] | np.ndarray, num_intervals: int) -> list[int]:
    """Solve exact 1D DP for strictly increasing knots 0 = l_0 < l_1 < ... < l_K = N.

    Minimizes sum_{k=1}^K (sum_{j=l_{k-1}+1}^{l_k} a_j)^2 in O(K * N^2) time.
    """
    arr = _to_positive_array(actions)
    n_blocks = int(arr.size)
    if num_intervals < 1 or num_intervals > n_blocks:
        raise ValueError(
            f"num_intervals must satisfy 1 <= K <= N, got K={num_intervals}, N={n_blocks}"
        )

    prefix = np.zeros(n_blocks + 1, dtype=np.float64)
    prefix[1:] = np.cumsum(arr)

    inf = float("inf")
    dp = np.full((num_intervals + 1, n_blocks + 1), inf, dtype=np.float64)
    parent = np.full((num_intervals + 1, n_blocks + 1), -1, dtype=np.int64)

    for i in range(1, n_blocks - (num_intervals - 1) + 1):
        dp[1, i] = float(prefix[i] ** 2)
        parent[1, i] = 0

    for k in range(2, num_intervals + 1):
        max_i = n_blocks - (num_intervals - k)
        for i in range(k, max_i + 1):
            best_cost = inf
            best_p = -1
            for p in range(k - 1, i):
                seg = float(prefix[i] - prefix[p])
                cost = float(dp[k - 1, p]) + seg * seg
                if cost < best_cost:
                    best_cost = cost
                    best_p = p
            dp[k, i] = best_cost
            parent[k, i] = best_p

    knots = [0] * (num_intervals + 1)
    curr = n_blocks
    for k in range(num_intervals, 0, -1):
        knots[k] = curr
        curr = int(parent[k, curr])
    knots[0] = 0

    _validate_knots(knots, n_blocks, num_intervals)
    return knots


def uniform_knots(num_blocks: int, num_intervals: int) -> list[int]:
    """Return strictly increasing uniform integer knots 0 = l_0 < ... < l_K = N."""
    if num_intervals < 1 or num_intervals > num_blocks:
        raise ValueError(
            f"num_intervals must satisfy 1 <= K <= N, got K={num_intervals}, N={num_blocks}"
        )
    knots = [0]
    for k in range(1, num_intervals):
        ideal = int(round(k * num_blocks / num_intervals))
        lo = knots[-1] + 1
        hi = num_blocks - (num_intervals - k)
        knots.append(max(lo, min(hi, ideal)))
    knots.append(num_blocks)
    _validate_knots(knots, num_blocks, num_intervals)
    return knots


def inverse_action_knots(actions: Sequence[float] | np.ndarray, num_intervals: int) -> list[int]:
    """Adversarial control: concentrate knots on low-action layers (solve DP on 1 / actions)."""
    arr = _to_positive_array(actions)
    inv = 1.0 / np.maximum(arr, 1e-8)
    return solve_optimal_knots(inv, num_intervals)


def compute_interval_action_cost(
    actions: Sequence[float] | np.ndarray,
    knots: Sequence[int],
) -> float:
    """Compute composite squared-action proxy J({l_k}) = sum_k (sum_{j in I_k} a_j)^2."""
    arr = _to_positive_array(actions)
    _validate_knots(list(knots), int(arr.size), len(knots) - 1)
    total = 0.0
    for k in range(1, len(knots)):
        seg = float(np.sum(arr[knots[k - 1] : knots[k]]))
        total += seg * seg
    return total


def compute_compression_efficiency_eta(
    actions: Sequence[float] | np.ndarray,
    adaptive_knots: Sequence[int],
    unif_knots: Sequence[int],
) -> float:
    """Compute Theorem 2 discrete compression efficiency ratio eta = J(adaptive) / J(uniform)."""
    j_adapt = compute_interval_action_cost(actions, adaptive_knots)
    j_unif = compute_interval_action_cost(actions, unif_knots)
    return float(j_adapt / max(j_unif, 1e-24))


def _validate_knots(knots: list[int], num_blocks: int, num_intervals: int) -> None:
    if len(knots) != num_intervals + 1:
        raise ValueError(f"Expected {num_intervals + 1} knots, got {len(knots)}")
    if knots[0] != 0 or knots[-1] != num_blocks:
        raise ValueError(f"Knots must start at 0 and end at {num_blocks}, got {knots}")
    if any(knots[i] >= knots[i + 1] for i in range(len(knots) - 1)):
        raise ValueError(f"Knots must be strictly increasing, got {knots}")
