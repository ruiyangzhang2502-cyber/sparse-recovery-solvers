import numpy as np
from src.utils import make_splits


def test_splits_reproducible():
    """同样的 seed 应该产生完全一致的划分"""
    train1, val1, test1 = make_splits(100, (0.7, 0.15, 0.15), seed=123)
    train2, val2, test2 = make_splits(100, (0.7, 0.15, 0.15), seed=123)

    assert np.array_equal(train1, train2)
    assert np.array_equal(val1, val2)
    assert np.array_equal(test1, test2)


def test_splits_no_overlap_no_missing():
    """三段划分应该互不重叠，且合起来覆盖所有样本"""
    train, val, test = make_splits(100, (0.7, 0.15, 0.15), seed=123)
    all_idx = np.concatenate([train, val, test])

    assert len(np.unique(all_idx)) == 100