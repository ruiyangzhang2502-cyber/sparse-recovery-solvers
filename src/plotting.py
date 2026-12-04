import numpy as np
import matplotlib.pyplot as plt


def plot_coherence_heatmap(G, save_path=None):
    """画 Gram 矩阵热力图，展示字典的相干性分布"""
    fig, ax = plt.subplots(figsize=(5, 5))

    im = ax.imshow(np.abs(G), cmap="viridis")
    fig.colorbar(im, ax=ax, label="Gram")

    ax.set_title("Dictionary Coherence (Gram Matrix)")
    ax.set_xlabel("atom index")
    ax.set_ylabel("atom index")

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)

    return fig


def plot_coefficient_stem(x_true, save_path=None):
    """画稀疏系数的 stem 图"""
    fig, ax = plt.subplots(figsize=(6, 4))

    ax.stem(x_true)
    ax.set_title("Sparse Coefficient Vector")
    ax.set_xlabel("index")
    ax.set_ylabel("value")

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)

    return fig


def plot_noise_comparison(y_true, y_high, y_low, snr_high_db, snr_low_db, save_path=None):
    """对比两个噪声水平下的观测信号"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)

    axes[0].plot(y_high, color="C0")
    axes[0].plot(y_true, color="gray", linestyle=":")
    axes[0].set_title(f"SNR = {snr_high_db} dB")
    axes[1].plot(y_low, color="C1")
    axes[1].plot(y_true, color="gray", linestyle=":")
    axes[1].set_title(f"SNR = {snr_low_db} dB")

    for ax in axes:
        ax.set_xlabel("sample index")
    axes[0].set_ylabel("y")

    fig.suptitle("Observation at Two Noise Levels")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)

    return fig


def plot_objective_comparison(method_names: list[str], history: list[dict], convergence_ep: list[int], x_lim: tuple, y_lim: tuple, save_path=None):
    """对比三个算法的 objective"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    convergence = history[0]["objective"][convergence_ep[0]]

    ax = axes[0]
    for idx, (name, hist, ep) in enumerate(zip(method_names, history, convergence_ep)):
        color = "C"+str(idx)
        ax.plot(hist["objective"], color=color, label=name)
        if ep != -1:
            ax.axvline(ep, color=color, linestyle="--", alpha=0.5, label=f"{name} converged @ {ep+1}")
    ax.axhline(convergence, color="gray", linestyle=":")
    ax.set_xlabel("iteration")
    ax.set_ylabel("objective")
    ax.legend()

    ax = axes[1]
    for idx, (name, hist, ep) in enumerate(zip(method_names, history, convergence_ep)):
        color = "C"+str(idx)
        ax.plot(hist["objective"], color=color)
    ax.axhline(convergence, color="gray", linestyle=":", label=f"convergence = {convergence:.2f}")
    ax.set_xlim(x_lim)
    ax.set_ylim(y_lim)
    ax.set_xlabel("iteration")
    ax.set_ylabel("objective")
    ax.legend()

    fig.suptitle("Convergence Comparison")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)

    return fig


def plot_admm_residuals(history: dict, convergence_ep: int, config, save_path=None):
    """比较 ADMM 两个 residuals"""
    fig, ax = plt.subplots(figsize=(6, 4))

    ax.semilogy(history["primal_residual"], label="Primal Residual")
    ax.semilogy(history["dual_residual"], label="Dual Residual")
    ax.axhline(config["admm"]["tol"], color="gray", linestyle=":")
    ax.axvline(convergence_ep, color="gray", linestyle=":", label=f"tol = {convergence_ep + 1}")

    ax.set_xlabel("iteration")
    ax.set_ylabel("residual (log scale)")
    ax.set_title("ADMM Primal/Dual Residual")
    ax.legend()

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)

    return fig


def plot_recovery_heatmap(results: dict, sparsity_list, snr_list, save_path=None):
    """Sparsity x & SNR y 的恢复误差热力图，数值为三算法平均值"""
    grid = np.zeros((len(snr_list), len(sparsity_list)))

    for i, snr in enumerate(snr_list):
        for j, sparsity in enumerate(sparsity_list):
            key = f"s{sparsity}_snr{snr}"
            avg_error = np.mean(list(results[key].values()))
            grid[i, j] = avg_error

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(grid, cmap="viridis", origin="lower")

    ax.set_xticks(range(len(sparsity_list)))
    ax.set_xticklabels(sparsity_list)
    ax.set_yticks(range(len(snr_list)))
    ax.set_yticklabels(snr_list)
    ax.set_xlabel("sparsity")
    ax.set_ylabel("snr_db")
    ax.set_title("Average Recovery Error (ISTA/FISTA/ADMM)")

    for i in range(len(snr_list)):
        for j in range(len(sparsity_list)):
            value = grid[i, j]
            text_color = "black" if value > grid.max() * 0.6 else "white"
            ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", color=text_color)

    fig.colorbar(im, ax=ax, label="relative recovery error")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)

    return fig