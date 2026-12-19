# Sparse recovery with ISTA, FISTA and ADMM

Can three different optimization algorithms recover the same sparse signal from just ten noisy measurements? These NumPy notebooks compare the solvers on a shared dictionary and show how noise and sparsity affect recovery.

[Main notebook](notebooks/experiments.ipynb) · [Batch results](notebooks/sanity_check.ipynb) · [Solvers](src/solvers.py) · [Run locally](#run-locally)

## Key results

**The number of nonzero coefficients mattered more than the choice of solver in these four settings.** At 20 dB, all three methods had a mean relative error near 0.24 for three nonzero coefficients and 0.63 for eight.

| Nonzero coefficients | SNR | ISTA | FISTA | ADMM |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 20 dB | 0.2438 | 0.2434 | 0.2434 |
| 3 | 10 dB | 0.4283 | 0.4287 | 0.4286 |
| 8 | 20 dB | 0.6290 | 0.6332 | 0.6322 |
| 8 | 10 dB | 0.7381 | 0.7453 | 0.7441 |

The [evaluation routine](src/evaluation.py) divides the Euclidean recovery error by the norm of the true signal, then averages over 100 signals per setting. Lower is better.

![Objective values over the first 25 iterations of ISTA, FISTA and ADMM on one signal](figures/convergence.png)

[Recovery heatmap](figures/sanity_check_heatmap.png) · [Effect of noise on measurements](figures/noise_comparison.png) · [ADMM residuals](figures/admm%20residual.png)

## Approach

Each solver minimizes the same objective with a 10 × 20 dictionary and a regularization weight of 0.1.

```math
\min_x \; \tfrac{1}{2}\lVert Dx-y\rVert_2^2 + 0.1\lVert x\rVert_1
```

- [ISTA](configs/ista.yaml) alternates a gradient step with soft thresholding.
- [FISTA](configs/fista.yaml) adds momentum to the ISTA update.
- [ADMM](configs/admm.yaml) splits the least-squares and sparsity terms and tracks primal and dual residuals.

The convergence plot shows the objective for one signal. The table measures recovery against known coefficients across a batch. These answer different questions.

## Run locally

From the repository root, install the dependencies and Jupyter, then run the data and split tests.

```bash
python -m pip install -r requirements.txt notebook
python -m pytest tests -q
jupyter notebook notebooks/experiments.ipynb
```

Open [sanity_check.ipynb](notebooks/sanity_check.ipynb) to reproduce the four rows above from the [included datasets](data/). The [batch notebook](notebooks/batch_data.ipynb) walks through data generation and splitting.

Optionally, `python scripts/run_sweep.py` regenerates six datasets in `data/` using [three sparsity levels and two noise levels](configs/sweep.yaml). This step writes the inputs. The notebooks run the solvers.

## License

[MIT](LICENSE) covers the code. The figures use CC BY-NC-ND 4.0.

[Ruiyang Zhang](https://github.com/ruiyangzhang2502-cyber) · [Learned sparse recovery with LISTA](https://github.com/ruiyangzhang2502-cyber/lista-sparse-coding)
