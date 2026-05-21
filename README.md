# Prox-NAG-GS for Composite Optimization

Numerical experiments for Prox-NAG-GS on deterministic and stochastic composite optimization problems with Elastic Net and Group Lasso regularization.

## Overview

This repository contains the experimental code used for the numerical section of the Prox-NAG-GS composite optimization.

We consider composite optimization problems of the form

```math
F(x)=f(x)+r(x),
```

where \(f\) is smooth and \(r\) is convex, nonsmooth, and proximable.

The experiments study both deterministic and stochastic settings.

## Repository structure

```text
prox-nag-gs-composite-optimization/
│
├── README.md
├── requirements.txt
│
├── notebooks/
│   ├── 01_deterministic_elastic_net.ipynb
│   ├── 02_stochastic_l1_softmax.ipynb
│   ├── 03_deterministic_group_lasso.ipynb
│   └── 04_stochastic_group_lasso.ipynb
│
├── results/
│   ├── deterministic_elastic_net/
│   ├── stochastic_l1_softmax/
│   ├── deterministic_group_lasso/
│   └── stochastic_group_lasso/
│
└── paper_figures/
    ├── deterministic_elastic_net/
    ├── stochastic_l1_softmax/
    ├── deterministic_group_lasso/
    └── stochastic_group_lasso/
```

## Benchmarks

### 1. Deterministic Elastic Net

We solve

```math
F(x)
=
\frac{1}{2}\|Ax-b\|_2^2
+
\frac{\lambda_2}{2}\|x\|_2^2
+
\lambda_1\|x\|_1.
```

Compared methods:

- ISTA
- FISTA
- Chambolle--Pock
- Prox-NAG-GS

This benchmark evaluates whether Prox-NAG-GS reaches the same solution as standard proximal baselines and whether it improves iteration efficiency.

### 2. Stochastic L1 Softmax Regression

We solve softmax regression on MNIST with entrywise L1 regularization:

```math
\min_W
\frac{1}{n}\sum_{i=1}^n \ell_i(W)
+
\lambda_1\|W\|_1
+
\frac{\lambda_2}{2}\|W\|_F^2.
```

Compared methods:

- Prox-SGD
- Prox-NAG-GS

The benchmark reports the full objective, data-fit term, regularization terms, test accuracy, sparsity, and wall-clock time.

### 3. Deterministic Group Lasso

We solve

```math
F(x)
=
\frac{1}{2}\|Ax-b\|_2^2
+
\frac{\lambda_2}{2}\|x\|_2^2
+
\lambda_g \sum_{G\in\mathcal{G}}\|x_G\|_2.
```

Compared methods:

- Group-ISTA
- Group-FISTA
- Group-CP
- Group Prox-NAG-GS

The groups are contiguous coordinate blocks of size 10.

### 4. Stochastic Group Lasso

We solve MNIST softmax regression with Group Lasso regularization:

```math
\min_W
\frac{1}{n}\sum_{i=1}^n \ell_i(W)
+
\lambda_g\sum_{G\in\mathcal{G}}\|W_G\|_2
+
\frac{\lambda_2}{2}\|W\|_F^2.
```

Compared methods:

- Group Prox-SGD
- Group Prox-NAG-GS

Each input pixel forms one group across the 10 output classes. This gives 784 groups of size 10.

## Reproducibility

All experiments are run over five random seeds.

Hyperparameters are tuned using Optuna with the same tuning budget for all methods inside each benchmark. In the deterministic experiments, tuning is based on the optimality gap. In the stochastic experiments, tuning is based on validation performance.

For stochastic experiments, the full regularized objective is evaluated on the full training set at the end of each epoch.

Runtime values are wall-clock measurements and are intended for relative comparison within the same implementation. Absolute timings may differ across hardware platforms and optimized implementations.

## Installation

Install the required packages with

```bash
pip install -r requirements.txt
```

Main dependencies:

```text
numpy
matplotlib
scikit-learn
torch
torchvision
optuna
pandas
jupyter
notebook
```

## Running the notebooks

The four main notebooks are in the `notebooks/` folder.

```bash
jupyter notebook notebooks/01_deterministic_elastic_net.ipynb
jupyter notebook notebooks/02_stochastic_l1_softmax.ipynb
jupyter notebook notebooks/03_deterministic_group_lasso.ipynb
jupyter notebook notebooks/04_stochastic_group_lasso.ipynb
```

Each notebook saves output files, summary tables, trajectories, and plots.

## Summary of empirical findings

The deterministic benchmarks show that Prox-NAG-GS reaches the same final objective as the baseline proximal methods while requiring fewer iterations. The strongest deterministic result is obtained on the Group Lasso benchmark, where Prox-NAG-GS also gives the lowest wall-clock time.

The stochastic benchmarks show a more mixed behavior. Prox-NAG-GS tends to reduce the smooth data-fit term more strongly, while Prox-SGD gives stronger sparsity and a lower full regularized objective. This behavior appears for both entrywise L1 regularization and Group Lasso regularization.

## Citation

A citation entry will be added once the preprint is available.
