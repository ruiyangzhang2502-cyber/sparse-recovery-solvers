import numpy as np
from src.data import generate_dataset


def make_test_config():
    return {
        "experiment": {"seed": 1},
        "dictionary": {"n_rows": 5, "n_cols": 8},
        "signal": {"n_samples": 10, "sparsity": 2, "snr_db": 20, "coherence_strength": 0.3}
    }


def test_generate_dataset_shapes():
    config = make_test_config()
    X_true, Y, D, sigmas = generate_dataset(config)

    assert X_true.shape == (10, 8)
    assert Y.shape == (10, 5)
    assert D.shape == (5, 8)
    assert sigmas.shape == (10,)


def test_generate_dataset_reproducible():
    config = make_test_config()
    X_true1, Y1, D1, _ = generate_dataset(config)
    X_true2, Y2, D2, _ = generate_dataset(config)

    assert np.array_equal(X_true1, X_true2)
    assert np.array_equal(Y1, Y2)
    assert np.array_equal(D1, D2)


def test_generate_dataset_sparsity():
    config = make_test_config()
    X_true, _, _, _ = generate_dataset(config)

    nonzero_count = np.count_nonzero(X_true, axis=1)
    assert np.all(nonzero_count == config["signal"]["sparsity"])