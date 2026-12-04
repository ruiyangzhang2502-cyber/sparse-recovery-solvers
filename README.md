# Sparse Recovery Solvers: ISTA, FISTA and ADMM

A compact, tested comparison of three first-order solvers for sparse signal recovery from noisy linear measurements.

## Problem

Recover a sparse coefficient vector `x` from `m` linear measurements `y = D x + noise`, where the dictionary `D` has a controllable coherence level. The default configuration uses a `10 x 20` dictionary, sparsity `K = 3`, `SNR = 20 dB`, and 100 synthetic instances. Configurable sweeps cover sparsity `K = 3, 5, 8` and `SNR = 10, 20 dB`.

Implemented solvers:

- **ISTA** — iterative soft-thresholding algorithm
- **FISTA** — accelerated ISTA
- **ADMM** — alternating direction method of multipliers

## Repository layout

```
configs/        YAML configuration (base + per-solver + sweep)
src/data.py     synthetic sparse data, dictionary generation, coherence
src/solvers.py  ISTA / FISTA / ADMM implementations
src/evaluation.py  recovery metrics
src/plotting.py    figures
scripts/run_sweep.py  sparsity x SNR sweep
notebooks/      experiment walkthroughs (experiments, sanity_check, batch_data)
tests/          data and split correctness tests
figures/        generated figures
data/           generated datasets (small, tracked)
```

## Reproduce

```bash
pip install -r requirements.txt
pytest tests -q
jupyter notebook notebooks/experiments.ipynb   # main walkthrough
python scripts/run_sweep.py                     # sparsity x SNR sweep
```

Figures are written to `figures/`. The `environment.yml` records the original conda environment (`SURF2026`).

![Convergence comparison](figures/convergence.png)
![Recovery under different noise levels](figures/noise_comparison.png)

## License

Code: MIT. Figures: CC BY-NC-ND 4.0.
