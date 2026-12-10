"""Task enumeration for null-swap contrasts."""
from typing import Sequence
from itertools import combinations
from math import comb


def build_order_tasks(
    feature_indices: Sequence[int],
    order: int,
    max_contexts_per_target: int | None = None,
) -> list[tuple[list[int], int]]:
    """
    Enumerate or subsample null-swap tasks for a fixed order.

    Parameters
    ----------
    feature_indices : sequence
        Indices/names of features to enumerate over
    order : int
        Order of interaction. context_size = order - 1.
        order=1: no context, each feature as target
        order=2: 1 context per target
        order=3: 2 contexts per target, etc.
    max_contexts_per_target : int, optional
        If set, randomly subsample contexts per target

    Returns
    -------
    list of tuples
        Each tuple is (context_indices, target_idx)

    Raises
    ------
    ValueError
        If order < 1 or order >= len(feature_indices)
    """
    if order < 1:
        raise ValueError("order must be >= 1")

    feature_indices = list(feature_indices)
    context_size = order - 1

    if context_size >= len(feature_indices) and feature_indices:
        raise ValueError("order is too large for the selected feature set")

    if not feature_indices:
        return []

    tasks: list[tuple[list[int], int]] = []

    for target_idx in feature_indices:
        if context_size == 0:
            # Order 1: no context
            tasks.append(([], target_idx))
            continue

        # Get all features except target
        candidates = [idx for idx in feature_indices if idx != target_idx]
        all_contexts = list(combinations(candidates, context_size))

        if max_contexts_per_target is None or len(all_contexts) <= max_contexts_per_target:
            chosen_contexts = all_contexts
        else:
            # Subsample (not implemented in this version)
            chosen_contexts = all_contexts[:max_contexts_per_target]

        tasks.extend((list(context), target_idx) for context in chosen_contexts)

    return tasks


def build_single_target_tasks(
    feature_indices: Sequence[int],
    target_idx: int,
) -> list[tuple[list[int], int]]:
    """
    Enumerate all contexts for a single target feature.

    Parameters
    ----------
    feature_indices : sequence
        All available feature indices
    target_idx : int
        Target feature index

    Returns
    -------
    list of tuples
        Each tuple is (context_indices, target_idx)

    Raises
    ------
    ValueError
        If target_idx not in feature_indices
    """
    feature_indices = list(feature_indices)

    if target_idx not in feature_indices:
        raise ValueError(f"target_idx {target_idx} not in feature_indices")

    candidates = [idx for idx in feature_indices if idx != target_idx]
    tasks: list[tuple[list[int], int]] = []

    # Enumerate all possible context subsets
    for context_size in range(len(candidates) + 1):
        for context in combinations(candidates, context_size):
            tasks.append((list(context), target_idx))

    return tasks
