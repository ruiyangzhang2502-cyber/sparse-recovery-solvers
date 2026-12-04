import numpy as np
from src.solvers import ista, fista, admm


def recovery_error(x_est, x_true):
    """计算相对恢复误差"""
    return np.linalg.norm(x_est - x_true, ord=2) / np.linalg.norm(x_true, ord=2)


def evaluate_setting(X_true, Y, D, config):
    """对一批数据集计算平均恢复误差"""
    errors = {"ista": [], "fista": [], "admm": []}

    for i in range(X_true.shape[0]):
        y = Y[i]
        x_true = X_true[i]

        x_ista, _, _ = ista(D, y, config)
        x_fista, _, _ = fista(D, y, config)
        x_admm, _, _ = admm(D, y, config)

        errors["ista"].append(recovery_error(x_ista, x_true))
        errors["fista"].append(recovery_error(x_fista, x_true))
        errors["admm"].append(recovery_error(x_admm, x_true))

    return {name: np.mean(vals) for name, vals in errors.items()}