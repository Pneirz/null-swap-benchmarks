import pytest
from itertools import combinations
from null_swap.tasks import build_order_tasks, build_single_target_tasks


def test_build_order_tasks_order1():
    """Test order-1 tasks (no context, all features as targets)."""
    features = [0, 1, 2]
    tasks = build_order_tasks(features, order=1)
    assert len(tasks) == 3
    assert ([], 0) in tasks
    assert ([], 1) in tasks
    assert ([], 2) in tasks


def test_build_order_tasks_order2():
    """Test order-2 tasks (1 context, varies target)."""
    features = [0, 1, 2]
    tasks = build_order_tasks(features, order=2)
    assert len(tasks) == 6
    assert ([0], 1) in tasks or ([1], 0) in tasks


def test_build_order_tasks_order3():
    """Test order-3 tasks."""
    features = [0, 1, 2, 3]
    tasks = build_order_tasks(features, order=3)
    assert len(tasks) == 12


def test_build_order_tasks_single_feature():
    """Test with single feature (order=1 only)."""
    features = [0]
    tasks = build_order_tasks(features, order=1)
    assert len(tasks) == 1
    assert ([], 0) in tasks


def test_build_order_tasks_invalid_order():
    """Test error on invalid order."""
    with pytest.raises(ValueError, match="order must be >= 1"):
        build_order_tasks([0, 1, 2], order=0)


def test_build_order_tasks_order_too_large():
    """Test error when order >= n_features."""
    with pytest.raises(ValueError, match="order is too large"):
        build_order_tasks([0, 1], order=3)


def test_build_single_target_tasks():
    """Test enumeration for single target with all contexts."""
    features = [0, 1, 2, 3]
    target_idx = 1
    tasks = build_single_target_tasks(features, target_idx)
    assert len(tasks) == 8
    for context, target in tasks:
        assert target == target_idx
        assert target_idx not in context


def test_build_single_target_tasks_single_feature():
    """Test single target with no other features."""
    features = [0]
    target_idx = 0
    tasks = build_single_target_tasks(features, target_idx)
    assert len(tasks) == 1
    assert ([], 0) in tasks
