import numpy as np
import yaml
import random


def load_config(*paths: str) -> dict:
    """从一个或多个 YAML 文件读取实验配置"""
    config = {}
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            config.update(yaml.safe_load(f))
    return config


def set_seed(seed: int) -> None:
    """固定随机种子，保证结果可复现"""
    random.seed(seed)
    np.random.seed(seed)


def make_splits(n_samples: int, ratios: tuple[float, float, float], seed: int):
    """
    生成可复现的 train/val/test 索引划分
    ratios: (train_ratio, val_ratio, test_ratio), 和为 1
    return: train_idx, val_idx, test_idx
    """
    assert abs(sum(ratios) - 1.0) < 1e-8, "ratios 必须和为 1"

    rng = np.random.default_rng(seed)
    idx = rng.permutation(n_samples)

    n_train = int(n_samples * ratios[0])
    n_val = int(n_samples * ratios[1])
    # test 拿剩下的

    train_idx = idx[:n_train]
    val_idx = idx[n_train : n_train+n_val]
    test_idx = idx[n_train + n_val:]

    return train_idx, val_idx, test_idx


def lipschitz_constant(D: np.ndarray) -> float:
    """计算 Lipschitz 常数"""
    # eigvalsh 返回从小到大的特征值
    return float(np.linalg.eigvalsh(D.T @ D)[-1])


def objective(D, y, x, lambda_):
    """计算 ISTA 目标函数值"""
    fidelity = 0.5 * (np.linalg.norm(D @ x - y, ord=2) ** 2)
    sparsity = lambda_ * np.linalg.norm(x, ord=1)
    return fidelity + sparsity


def residual(x_new, x_old):
    """计算相邻两次迭代的变化量，用于 ISTA,FISTA 判断收敛"""
    return np.linalg.norm(x_new - x_old, ord=2) / max(np.linalg.norm(x_new, ord=2), 1.0)


def admm_residuals(x, z, z_old, rho):
    """计算 ADMM 的 primal residual (x-z 差距) 和 dual residual (z 的变化量)"""
    primal = np.linalg.norm(x - z, ord=2)
    dual = rho * np.linalg.norm(z - z_old, ord=2)
    return primal, dual


def soft_thresholding(v, tau):
    """软阈值算子"""
    return np.sign(v) * np.maximum(np.abs(v) - tau, 0)