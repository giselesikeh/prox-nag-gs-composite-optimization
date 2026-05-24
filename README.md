# Prox-NAG-GS for Composite Optimization

Numerical experiments for Prox-NAG-GS on deterministic and stochastic composite optimization problems with Elastic Net and Group Lasso regularization.

## Overview

This repository contains the experimental code used for the numerical section of the Prox-NAG-GS composite optimization paper.

We consider composite optimization problems of the form

```math
F(x)=f(x)+r(x),
```

where $f$ is smooth and $r$ is convex, potentially nonsmooth, and proximable.

The experiments study both deterministic and stochastic settings. The repository also includes a theory-supporting diagnostic notebook for the conservative regime \(\widehat{\mu}=L\), which is the sufficient condition used in the convergence proof.

## Repository structure

```text
prox-nag-gs-composite-optimization/
│
├── README.md
├── requirements.txt
│
├── 01_deterministic_elastic_net.ipynb
├── 02_stochastic_l1_softmax.ipynb
├── 03_deterministic_group_lasso.ipynb
├── 04_stochastic_group_lasso.ipynb
<<<<<<< HEAD
├── 05_theory_mu_hat_equals_L_diagnostic.ipynb
│
├── results/
│   ├── deterministic_elastic_net/
│   ├── stochastic_l1_softmax/
│   ├── deterministic_group_lasso/
│   └── stochastic_group_lasso/
=======
│
├── data/
│   └── MNIST/
│
└── results/
    ├── deterministic_elastic_net/
    ├── deterministic_group_lasso/
    ├── stochastic_group_lasso/
    └── stochastic_l1_softmax/

>>>>>>> 1a519cebdca50603e349a72f5c230565c28d4b31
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

### 5. Theory Diagnostic: \(\widehat{\mu}=L\)

This notebook runs Prox-NAG-GS in the deterministic regime covered by the convergence proof:

```math
\widehat{\mu}=L,
```

where \(L\) is the smoothness constant of the smooth part \(f\).

The notebook records:

- objective gaps \(F(x_k)-F^\star\) and \(F(v_k)-F^\star\);
- the augmented Lyapunov quantity used in the proof;
- the theoretical contraction factor;
- the mismatch-absorption diagnostic;
- CSV files containing the full convergence history.

This experiment supports the theoretical condition used in the deterministic convergence analysis.

## Reproducibility

All main experiments are run over five random seeds.

Hyperparameters are tuned using Optuna with the same tuning budget for all methods inside each benchmark. In the deterministic experiments, tuning is based on the optimality gap. In the stochastic experiments, tuning is based on validation performance.

For stochastic experiments, the full regularized objective is evaluated on the full training set at the end of each epoch.

The experiments were run in Google Colab using an A100 GPU runtime.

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
```

## Running the notebooks

<<<<<<< HEAD
The five main notebooks are in the project root directory.

```text
01_deterministic_elastic_net.ipynb
02_stochastic_l1_softmax.ipynb
03_deterministic_group_lasso.ipynb
04_stochastic_group_lasso.ipynb
05_theory_mu_hat_equals_L_diagnostic.ipynb
=======
The four main notebooks are in the root folder.

```bash
jupyter notebook 01_deterministic_elastic_net.ipynb
jupyter notebook 02_stochastic_l1_softmax.ipynb
jupyter notebook 03_deterministic_group_lasso.ipynb
jupyter notebook 04_stochastic_group_lasso.ipynb
>>>>>>> 1a519cebdca50603e349a72f5c230565c28d4b31
```

Each notebook saves output files, summary tables, trajectories, and plots.

## Summary of empirical findings

The deterministic benchmarks show that Prox-NAG-GS reaches the same final objective as the baseline proximal methods while requiring fewer iterations. The strongest deterministic result is obtained on the Group Lasso benchmark, where Prox-NAG-GS also gives the lowest wall-clock time.

The stochastic benchmarks show a more mixed behavior. Prox-NAG-GS tends to reduce the smooth data-fit term more strongly, while Prox-SGD gives stronger sparsity and a lower full regularized objective. This behavior appears for both entrywise L1 regularization and Group Lasso regularization.

<<<<<<< HEAD
The theory diagnostic confirms that, in the conservative regime \(\widehat{\mu}=L\), the objective gaps decrease, the Lyapunov quantity follows the expected contraction trend, and the mismatch-absorption diagnostic remains nonpositive.

## Citation

A citation entry will be added once the preprint is available.
=======
---

## 📄 Citation

If you use Prox-NAG-GS in your research, please cite our paper:

```bibtex
@misc{XX2026XXXX,
      title={Prox-NAG-GS: A Semi-Implicit Proximal Method for Composite Optimization}, 
      author={Sikeh Gisele Wiykiynyuy and Kelvin Asu Ekuri and Valentin Leplat},
      year={2026},
      eprint={2605.XXXXX},
      archivePrefix={arXiv},
      primaryClass={math.OC},
      url={https://arxiv.org/abs/2605.XXXXX}, 
}
```

## 📄 License

This project is licensed under the **MIT License** (see `LICENSE`).

**Key points (MIT):**

>>>>>>> 1a519cebdca50603e349a72f5c230565c28d4b31
