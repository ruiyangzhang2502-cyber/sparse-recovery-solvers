import numpy as np
from src.utils import lipschitz_constant, soft_thresholding, objective, residual, admm_residuals


def ista(D, y, config):
    """
    return: x, history, convergence_ep
    """
    epochs = config["ista"]["max_iter"]
    lambda_ = config["ista"]["lambda_"]
    tol = config["ista"]["tol"]
    m = D.shape[1]

    L = lipschitz_constant(D)

    x = np.zeros(m)
    history = {}

    epoch = 0
    convergence_ep = -1
    for epoch in range(epochs):
        x_old = x.copy()
        
        grad = D.T @ (D @ x - y)
        v = x - (1 / L) * grad
        x = soft_thresholding(v, lambda_/L)

        history.setdefault("objective", []).append(objective(D, y, x, lambda_))

        if convergence_ep == -1 and residual(x, x_old) <= tol:
            convergence_ep = epoch

    return x, history, convergence_ep


def fista(D, y, config):
    """
    return: x, history, convergence_ep
    """
    epochs = config["fista"]["max_iter"]
    lambda_ = config["fista"]["lambda_"]
    tol = config["fista"]["tol"]
    t = config["fista"]["t"]
    m = D.shape[1]

    L = lipschitz_constant(D)

    x = np.zeros(m)
    x_prev = np.zeros(m)
    history = {}

    epoch = 0
    convergence_ep = -1
    for epoch in range(epochs):
        x_old = x.copy()

        t_next = (1 + np.sqrt(1 + 4 * (t ** 2))) / 2
        momentum = (t - 1) / t_next
        y_momentum = x + momentum * (x - x_prev)

        grad = D.T @ (D @ y_momentum - y)
        v = y_momentum - (1 / L) * grad

        x_prev = x.copy()
        x = soft_thresholding(v, lambda_/L)
        t = t_next

        history.setdefault("objective", []).append(objective(D, y, x, lambda_))

        if convergence_ep == -1 and residual(x, x_old) <= tol:
            convergence_ep = epoch

    return x, history, convergence_ep


def admm(D, y, config):
    """
    return: z, history, convergence_ep
    """
    epochs = config["admm"]["max_iter"]
    lambda_ = config["admm"]["lambda_"]
    rho = config["admm"]["rho"]
    tol = config["admm"]["tol"]
    m = D.shape[1]

    I = np.eye(m)
    Q = np.linalg.inv(D.T @ D + rho * I)
    DTy = D.T @ y

    x = np.zeros(m)
    z = np.zeros(m)
    u = np.zeros(m)

    history = {}

    epoch = 0
    convergence_ep = -1
    for epoch in range(epochs):
        z_old = z.copy()
        x = Q @ (DTy + rho * z - u)
        z = soft_thresholding(x + (u / rho), lambda_ / rho)
        u = u + rho * (x - z)

        primal_res, dual_res = admm_residuals(x, z, z_old, rho)

        history.setdefault("objective", []).append(objective(D, y, z, lambda_))
        history.setdefault("primal_residual", []).append(primal_res)
        history.setdefault("dual_residual", []).append(dual_res)

        if convergence_ep == -1 and primal_res <= tol and dual_res <= tol:
            convergence_ep = epoch

    return z, history, convergence_ep
