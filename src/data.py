import numpy as np


def generate_data(config: dict):
    """
    生成信号和字典
    return: x_true, D, y, sigma
    """
    n, m = config["dictionary"]["n_rows"], config["dictionary"]["n_cols"]
    s = config["signal"]["sparsity"]
    snr_db = config["signal"]["snr_db"]
    coherence_strength = config["signal"]["coherence_strength"]
    seed = config["experiment"]["seed"]

    ss = np.random.SeedSequence(seed)
    dict_seed, coef_seed, noise_seed = ss.spawn(3)

    rng = np.random.default_rng(dict_seed)
    common = rng.standard_normal((n, 1))
    D = rng.standard_normal((n, m)) + coherence_strength * common # 相关性
    D = D / np.linalg.norm(D, axis=0)   # 列归一化

    x_true = sample_sparse_coefficients(m, s, seed=coef_seed)
    y, sigma = forward_model(D, x_true, snr_db, seed=noise_seed)

    return x_true, D, y, sigma


def generate_dataset(config: dict):
    """
    生成一批样本，共享同一个字典 D
    使用 SeedSequence.spawn 保证字典与每个样本的随机流相互独立
    return: X_true (n_samples, m), Y (n_samples, n), D, sigmas ( n_samples,)
    """
    n, m = config["dictionary"]["n_rows"], config["dictionary"]["n_cols"]
    s = config["signal"]["sparsity"]
    snr_db = config["signal"]["snr_db"]
    coherence_strength = config["signal"]["coherence_strength"]
    n_samples = config["signal"]["n_samples"]
    seed = config["experiment"]["seed"]

    ss = np.random.SeedSequence(seed)
    child_seeds = ss.spawn(n_samples + 1)

    rng_dict = np.random.default_rng(child_seeds[0])
    common = rng_dict.standard_normal((n, 1))
    D = rng_dict.standard_normal((n, m)) + coherence_strength * common
    D = D / np.linalg.norm(D, axis=0)

    X_true = np.zeros((n_samples, m))
    Y = np.zeros((n_samples, n))
    sigmas = np.zeros((n_samples))

    for i in range(n_samples):
        coef_seed, noise_seed = child_seeds[i + 1].spawn(2)

        x_true = sample_sparse_coefficients(m ,s, seed=coef_seed)
        y, sigma = forward_model(D, x_true, snr_db, seed=noise_seed)
        
        X_true[i] = x_true
        Y[i] = y
        sigmas[i] = sigma

    return X_true, Y, D, sigmas


def coherence(D):
    """
    return: mu(D) = max_{i != j} |D_i^T D_j|
    """
    G = D.T @ D             # Gram 矩阵 (m, m)
    np.fill_diagonal(G, 0)  # 排除 i == j
    mu = np.max(np.abs(G))
    return mu, G


def coherence_bound(k):
    """
    稀疏度为 k 时，唯一性定理给出的 mu_max = 1/(2k-1)
    """
    return 1.0 / (2 * k - 1)


def sample_sparse_coefficients(m, s, seed=None):
    """
    随机选支撑集，赋标准正态值，其余为 0
    """
    rng = np.random.default_rng(seed)
    x_true = np.zeros(m)
    idx = rng.choice(m, s, replace=False)
    x_true[idx] = rng.standard_normal(s)

    return x_true


def forward_model(D, x, snr_db, seed=None):
    """
    计算 sigma = ||Dx|| / sqrt(n * 10^(snr_db / 10))，加噪声，返回 y, sigma
    """
    rng = np.random.default_rng(seed)
    n = D.shape[0]
    clean_signal = D @ x
    signal_norm = np.linalg.norm(D @ x, ord=2)
    sigma = signal_norm / np.sqrt(n * (10 ** (snr_db / 10)))
    noise = sigma * rng.standard_normal(n)
    y = clean_signal + noise

    return y, sigma